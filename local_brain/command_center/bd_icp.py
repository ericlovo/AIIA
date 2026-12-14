"""Private per-bot ICP profiles and do-not-prospect lists, loaded from outside git.

Files live on the Mini under ~/.aiia-private/bd-icp/<bot_id>/ (mode 0700).
Missing files leave targeting unchanged. Malformed files fail closed for that
bot: they are unused, logged without contents, and surfaced on the snapshot.
"""

from __future__ import annotations

import contextvars
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from .bd_lanes import DEFAULT_QUERY_FAMILIES, SRG_HEALTHCARE, display_label_error

logger = logging.getLogger(__name__)

ENV_ICP_DIR = "AIIA_BD_ICP_DIR"
SUPPRESSED_REASON = "suppressed_existing_customer_pipeline"
_BOT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}")
_LEGAL_SUFFIXES = {
    "inc",
    "llc",
    "ltd",
    "co",
    "corp",
    "corporation",
    "incorporated",
    "limited",
    "company",
    "lp",
    "pllc",
    "pc",
    "plc",
}
# Organization-type words that may be dropped from either edge after the legal
# suffix pass. Place types (county/city/town/village) and distinguishing words
# such as health, hospital, school, district, systems, paper, and foods are
# kept. "commissioners" covers "Board of Commissioners"-style civic suffixes.
_GENERIC_ORG_TOKENS = _LEGAL_SUFFIXES | {
    "government",
    "govt",
    "department",
    "dept",
    "office",
    "board",
    "authority",
    "group",
    "holdings",
    "commissioners",
    "commission",
}
_EDGE_STOPWORDS = frozenset({"of", "the", "a", "an"})
_DROPPABLE_ORG_TOKENS = _GENERIC_ORG_TOKENS | _EDGE_STOPWORDS
_PLACE_TYPES = frozenset({"county", "city", "town", "village"})
_SCHOOL_FILLER_FOLLOWERS = frozenset({"school", "district"})
_active_profile = contextvars.ContextVar("bd_icp_profile", default=None)


def default_icp_dir():
    return Path.home() / ".aiia-private" / "bd-icp"


def resolve_icp_dir(directory=None, config=None):
    if isinstance(directory, (str, Path)) and str(directory).strip():
        return Path(directory).expanduser()
    env = os.getenv(ENV_ICP_DIR, "")
    if isinstance(env, str) and env.strip():
        return Path(env).expanduser()
    if isinstance(config, dict):
        configured = config.get("icp_dir")
        if isinstance(configured, str) and configured.strip():
            return Path(configured).expanduser()
    return default_icp_dir()


def resolve_lane_folder(bot_id, *, directory=None, config=None, bot=None):
    """Folder that holds this lane's ICP and suppression files.

    A per-bot `icp_dir` is the private folder itself (files live there, not in
    a nested bot-id directory) so two lanes never share or merge files. The
    shared root (`AIIA_BD_ICP_DIR` / roster `icp_dir` / default) still uses
    `<root>/<bot_id>/`.
    """
    if isinstance(bot, dict):
        lane = bot.get("icp_dir")
        if isinstance(lane, str) and lane.strip():
            return Path(lane).expanduser()
    return resolve_icp_dir(directory, config) / bot_id


def _has_distinguishing_token(tokens):
    return any(token not in _DROPPABLE_ORG_TOKENS for token in tokens)


def _strip_generic_edge_tokens(tokens):
    """Drop leading/trailing generic org-type words and leftover of/the/a/an.

    Always keeps at least one distinguishing (non-generic) token. Names that
    are only generic words are left unchanged so they cannot collapse to a
    single generic token and collide with unrelated organizations.
    """
    if not tokens or not _has_distinguishing_token(tokens):
        return list(tokens)
    tokens = list(tokens)
    while tokens:
        if tokens[0] in _DROPPABLE_ORG_TOKENS:
            candidate = tokens[1:]
            if _has_distinguishing_token(candidate):
                tokens = candidate
                continue
        if tokens[-1] in _DROPPABLE_ORG_TOKENS:
            candidate = tokens[:-1]
            if _has_distinguishing_token(candidate):
                tokens = candidate
                continue
        break
    return tokens


def _canonicalize_place_prefix(tokens):
    """Treat 'county of example' as 'example county' (same for city/town/village)."""
    if len(tokens) >= 3 and tokens[0] in _PLACE_TYPES and tokens[1] == "of":
        place = tokens[0]
        rest = tokens[2:]
        if rest and rest[-1] != place:
            return rest + [place]
        return list(rest)
    return list(tokens)


def _drop_area_school_filler(tokens):
    """Drop 'area' when it sits between a name and school/district.

    'example area school district' → 'example school district'. A leading
    'area' with no preceding name is kept so 'Area School District' does not
    collapse onto every school district.
    """
    result = []
    for index, token in enumerate(tokens):
        next_token = tokens[index + 1] if index + 1 < len(tokens) else ""
        if token == "area" and index > 0 and next_token in _SCHOOL_FILLER_FOLLOWERS:
            continue
        result.append(token)
    return result


def normalize_org_name(name):
    """Casefold, strip punctuation/suffixes/parentheticals, and unify &/and.

    Additive core-name pass, in order: drop leading articles and trailing
    legal suffixes; drop leading/trailing generic org-type tokens; rewrite
    'X of Name' to 'Name X' for county/city/town/village; drop 'area' before
    school/district; drop generic edge tokens again. Generic-only names are
    not reduced further.
    """
    if not isinstance(name, str):
        return ""
    text = name.casefold().replace("&", " and ")
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\s+[-–—]\s+.*$", " ", text)
    text = re.sub(r"[^\w\s]+", " ", text, flags=re.UNICODE)
    tokens = [token for token in text.split() if token]
    if tokens and tokens[0] in {"the", "a", "an"}:
        tokens = tokens[1:]
    while tokens and tokens[-1] in _LEGAL_SUFFIXES:
        tokens.pop()
    tokens = _strip_generic_edge_tokens(tokens)
    tokens = _canonicalize_place_prefix(tokens)
    tokens = _drop_area_school_filler(tokens)
    tokens = _strip_generic_edge_tokens(tokens)
    return " ".join(tokens)


def _contiguous_tokens(needles, haystack):
    if not needles or len(needles) > len(haystack):
        return False
    width = len(needles)
    for start in range(len(haystack) - width + 1):
        if haystack[start : start + width] == needles:
            return True
    return False


def org_names_match(candidate, suppressed):
    """Exact normalized match, else a conservative token-overlap/fuzzy match.

    One-token rule: after normalization, a single remaining core token matches
    only an identical core string. It never matches a longer core that merely
    contains that token. 'Northwind' does not match 'Northwind Foods'; both
    names must be identical after generic-token stripping. Contiguous-token
    overlap (shorter fully inside longer at ratio >= 0.7) and the shared-token
    fuzzy check (two or more shared tokens and SequenceMatcher ratio >= 0.9)
    still require at least two tokens on each side, as before.
    """
    left = normalize_org_name(candidate)
    right = normalize_org_name(suppressed)
    if not left or not right:
        return False
    if left == right:
        return True
    left_tokens, right_tokens = left.split(), right.split()
    # One-token cores already failed the identical-string check above.
    if len(left_tokens) < 2 or len(right_tokens) < 2:
        return False
    shorter, longer = (
        (left_tokens, right_tokens)
        if len(left_tokens) <= len(right_tokens)
        else (right_tokens, left_tokens)
    )
    if _contiguous_tokens(shorter, longer) and len(shorter) / len(longer) >= 0.7:
        return True
    shared = len(set(left_tokens) & set(right_tokens))
    return shared >= 2 and SequenceMatcher(None, left, right).ratio() >= 0.9


def matching_suppressed_org(name, organizations):
    if not isinstance(name, str) or not name.strip():
        return None
    for organization in organizations or ():
        if org_names_match(name, organization):
            return organization
    return None


def matches_suppression(name, organizations):
    return matching_suppressed_org(name, organizations) is not None


def _is_unit_ratio(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and 0 <= value <= 1


def sits_ratio(value):
    """Parse typical_ratio_of_sits: one number or a list of 1-2 numbers in [0, 1]."""
    if _is_unit_ratio(value):
        return (float(value),)
    if isinstance(value, list) and 1 <= len(value) <= 2:
        parsed = []
        for item in value:
            if isinstance(item, (list, dict, str, bool)) or not _is_unit_ratio(item):
                return None
            parsed.append(float(item))
        return tuple(parsed)
    return None


def sits_ratio_label(value):
    parsed = sits_ratio(value)
    if not parsed:
        return ""
    percents = [int(round(item * 100)) for item in parsed]
    low, high = min(percents), max(percents)
    if low == high:
        return f"{low}% of SITS"
    return f"{low}-{high}% of SITS"


def _strings(value, limit=8):
    if not isinstance(value, list):
        return []
    items = []
    for item in value:
        if isinstance(item, str) and item.strip():
            items.append(item.strip())
        if len(items) >= limit:
            break
    return items


def _quote_term(term):
    if " " in term or any(char in term for char in "()"):
        return '"' + term.replace('"', "") + '"'
    return term


def _or_group(terms):
    quoted = [_quote_term(term) for term in terms if term]
    if not quoted:
        return ""
    if len(quoted) == 1:
        return quoted[0]
    return "(" + " OR ".join(quoted) + ")"


QUERY_EXTRA_LIMIT = 280


def _fit_group(terms, limit):
    """Longest leading run of terms whose OR group fits; a group is never cut mid-term."""
    kept = list(terms)
    while kept and len(_or_group(kept)) > limit:
        kept.pop()
    return _or_group(kept)


def _family_variants(families):
    if not isinstance(families, (list, tuple)):
        return []
    variants = []
    for family in families:
        if not isinstance(family, dict):
            continue
        label = family.get("id")
        if not isinstance(label, str) or not label.strip():
            continue
        group = _fit_group(_strings(family.get("terms"), 8), QUERY_EXTRA_LIMIT)
        if group:
            variants.append((label.strip(), group))
    return variants


def query_variants(profile, segment=None):
    """Google News extras as (label, terms) variants, rotated one per run.

    Trigger-family lanes (srg-healthcare) rotate query_families from the ICP,
    or the shipped default families when no ICP is loaded. Other lanes keep
    geography / buyers / sectors: requiring all three together matches almost
    nothing, so priority geography stays in every variant and buyers or
    sectors refine it one at a time. No profile yields the single base variant.
    """
    icp = profile.icp if isinstance(profile, BotIcpProfile) else None
    families = _family_variants(icp.get("query_families") if isinstance(icp, dict) else None)
    if not families and segment == SRG_HEALTHCARE:
        families = _family_variants(DEFAULT_QUERY_FAMILIES)
    if families:
        return families
    if not icp:
        return [("base", "")]
    buyers = icp.get("buyer_types") if isinstance(icp.get("buyer_types"), dict) else {}
    region = icp.get("geography") if isinstance(icp.get("geography"), dict) else {}
    geography = _fit_group(
        _strings(region.get("priority_1"), 4) + _strings(region.get("priority_2"), 3),
        QUERY_EXTRA_LIMIT,
    )
    room = QUERY_EXTRA_LIMIT - (len(geography) + 1 if geography else 0)
    variants = [("geography", geography)] if geography else []
    for label, terms in (
        ("buyers", _strings(buyers.get("hot"), 6)),
        ("sectors", _strings(icp.get("employer_sectors"), 4)),
    ):
        group = _fit_group(terms, room)
        if group:
            variants.append(
                (f"geography+{label}", f"{geography} {group}") if geography else (label, group)
            )
    return variants or [("base", "")]


@dataclass
class BotIcpProfile:
    bot_id: str
    loaded: bool = False
    status: str = "absent"
    error: str | None = None
    customer: str | None = None
    icp: dict | None = None
    organizations: tuple = field(default_factory=tuple)

    @property
    def suppression_count(self):
        return len(self.organizations)

    def summary(self, limit=1500):
        """Compact targeting guidance. No customer name and no suppression orgs."""
        if not self.loaded or not isinstance(self.icp, dict):
            return ""
        icp = self.icp
        buyers = icp.get("buyer_types") if isinstance(icp.get("buyer_types"), dict) else {}
        geography = icp.get("geography") if isinstance(icp.get("geography"), dict) else {}
        channels = icp.get("channels") if isinstance(icp.get("channels"), dict) else {}
        hot = ", ".join(_strings(buyers.get("hot")))
        down = ", ".join(_strings(buyers.get("downweight"), 6))
        priority = ", ".join(_strings(geography.get("priority_1"), 6))
        secondary = ", ".join(_strings(geography.get("priority_2"), 4))
        known = ", ".join(_strings(channels.get("known"), 6))
        treat = channels.get("treat_as")
        if not isinstance(treat, str) or not treat.strip():
            treat = "channel/partner, not end buyer"
        else:
            treat = treat.strip()
        product_bits = []
        products = icp.get("products")
        if isinstance(products, dict):
            for code, spec in list(products.items())[:6]:
                if not isinstance(code, str) or not code.strip():
                    continue
                if isinstance(spec, dict) and isinstance(spec.get("name"), str) and spec["name"]:
                    bit = f"{code.strip()}: {spec['name'].strip()}"
                    ratio = sits_ratio_label(spec.get("typical_ratio_of_sits"))
                    if ratio:
                        bit += f" ({ratio})"
                    product_bits.append(bit)
                else:
                    product_bits.append(code.strip())
        lines = ["ICP targeting guidance (not a prospect or customer list):"]
        if hot:
            lines.append(f"Prefer buyer types: {hot}.")
        if down:
            lines.append(f"Downweight lanes: {down}.")
        if priority or secondary:
            geo = f"Geography priority: {priority}" if priority else "Geography priority"
            if secondary:
                geo += f"; then {secondary}"
            lines.append(geo + ".")
        if known:
            lines.append(f"Channels ({known}) are {treat}.")
        else:
            lines.append(f"Brokers, co-ops, and health plans are {treat}.")
        if product_bits:
            lines.append("Product emphasis: " + "; ".join(product_bits) + ".")
        sectors = ", ".join(_strings(icp.get("employer_sectors"), 6))
        size = icp.get("employer_size") if isinstance(icp.get("employer_size"), str) else ""
        employer = []
        if sectors:
            employer.append(sectors)
        if size.strip():
            employer.append("size " + size.strip())
        if employer:
            lines.append("Employers: " + "; ".join(employer) + ".")
        offers = icp.get("offers")
        if isinstance(offers, list):
            names = []
            for item in offers[:8]:
                if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"]:
                    names.append(item["name"].strip())
            if names:
                lines.append("Offer fit lanes: " + "; ".join(names) + ".")
        families = icp.get("query_families")
        if isinstance(families, list):
            labels = []
            for item in families[:6]:
                if not isinstance(item, dict):
                    continue
                label = item.get("label") or item.get("id")
                if isinstance(label, str) and label.strip():
                    labels.append(label.strip())
            if labels:
                lines.append("Trigger families: " + "; ".join(labels) + ".")
        text = " ".join(lines)
        if len(text) > limit:
            text = text[: limit - 3].rsplit(" ", 1)[0] + "..."
        return text

    def public_fields(self):
        """Snapshot projection: counts and customer label, never suppression names."""
        fields = {
            "icp_loaded": self.loaded,
            "icp_customer": self.customer if self.status != "error" else None,
            "icp_status": self.status,
            "suppression_count": 0 if self.status == "error" else self.suppression_count,
        }
        if self.status == "error" and self.error:
            fields["icp_error"] = self.error
        return fields


def activate(profile):
    usable = profile if isinstance(profile, BotIcpProfile) and profile.status == "ok" else None
    return _active_profile.set(usable)


def deactivate(token):
    _active_profile.reset(token)


def current_profile():
    return _active_profile.get()


def current_summary():
    profile = current_profile()
    return profile.summary() if profile and profile.loaded else ""


def current_organizations():
    profile = current_profile()
    return profile.organizations if profile else ()


def _valid_bot_id(bot_id):
    return isinstance(bot_id, str) and _BOT_ID.fullmatch(bot_id)


def _read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _nonempty_str(value):
    return isinstance(value, str) and bool(value.strip())


def _str_list(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _fail_closed_log(bot_id, error, key=None):
    if isinstance(key, str) and key:
        logger.warning("BD ICP for bot %s failed closed: %s key=%s", bot_id, error, key)
    else:
        logger.warning("BD ICP for bot %s failed closed: %s", bot_id, error)


def _lane_tenants(data):
    if "tenant_ids" in data:
        return data.get("tenant_ids"), "tenant_ids"
    if "tenant_id" in data:
        value = data.get("tenant_id")
        return [value] if isinstance(value, str) else value, "tenant_id"
    return None, None


def _lane_owns_file(data, bot_id, tenant_id, error):
    """A file belongs to exactly one bot; optional tenant must match this lane.

    Multi-bot `bot_ids` are skipped, never merged, so one client's do-not-prospect
    list cannot leak into another lane even if both files sit in one folder.
    """
    bot_ids = data.get("bot_ids")
    if (
        not isinstance(bot_ids, list)
        or not bot_ids
        or any(not _nonempty_str(item) for item in bot_ids)
    ):
        return error, "bot_ids"
    if bot_ids != [bot_id]:
        return "skip", None
    tenants, tenant_key = _lane_tenants(data)
    if tenant_key is not None:
        if not _str_list(tenants) or not tenants or any(not item.strip() for item in tenants):
            return error, tenant_key
        if tenant_id and tenant_id not in tenants:
            return "skip", None
    return "ok", None


def _validate_query_families(data):
    families = data.get("query_families")
    if families is None:
        return None
    if not isinstance(families, list) or not families:
        return "query_families"
    for family in families:
        if not isinstance(family, dict) or not _nonempty_str(family.get("id")):
            return "query_families"
        if not _str_list(family.get("terms")) or not family.get("terms"):
            return "query_families"
        if "label" in family and not _nonempty_str(family.get("label")):
            return "query_families"
    return None


def _validate_offers(data):
    offers = data.get("offers")
    if offers is None:
        return None
    if not isinstance(offers, list) or not offers:
        return "offers"
    for offer in offers:
        if not isinstance(offer, dict):
            return "offers"
        if not _nonempty_str(offer.get("id")) or not _nonempty_str(offer.get("name")):
            return "offers"
        if not _str_list(offer.get("triggers")) or not offer.get("triggers"):
            return "offers"
    return None


def _validate_icp(data, bot_id, tenant_id=None):
    if data.get("version") != 1:
        return "malformed_icp_profile", "version"
    owned, key = _lane_owns_file(data, bot_id, tenant_id, "malformed_icp_profile")
    if owned != "ok":
        return owned, key
    for key in ("customer", "updated", "source", "employer_size", "stages_note"):
        if not _nonempty_str(data.get(key)):
            return "malformed_icp_profile", key
    buyers = data.get("buyer_types")
    if (
        not isinstance(buyers, dict)
        or not _str_list(buyers.get("hot"))
        or not _str_list(buyers.get("downweight"))
    ):
        return "malformed_icp_profile", "buyer_types"
    if not _str_list(data.get("employer_sectors")):
        return "malformed_icp_profile", "employer_sectors"
    if not _str_list(data.get("signals")):
        return "malformed_icp_profile", "signals"
    geography = data.get("geography")
    if not isinstance(geography, dict) or any(
        not _str_list(geography.get(key)) for key in ("priority_1", "priority_2", "lower")
    ):
        return "malformed_icp_profile", "geography"
    products = data.get("products")
    if not isinstance(products, dict):
        return "malformed_icp_profile", "products"
    for spec in products.values():
        if not isinstance(spec, dict) or not _nonempty_str(spec.get("name")):
            return "malformed_icp_profile", "products"
        if "value_share" in spec:
            share = spec["value_share"]
            if (
                isinstance(share, bool)
                or not isinstance(share, (int, float))
                or not math.isfinite(share)
            ):
                return "malformed_icp_profile", "products"
        if "typical_ratio_of_sits" in spec and sits_ratio(spec["typical_ratio_of_sits"]) is None:
            return "malformed_icp_profile", "products"
    channels = data.get("channels")
    if (
        not isinstance(channels, dict)
        or not _nonempty_str(channels.get("treat_as"))
        or not _str_list(channels.get("known"))
    ):
        return "malformed_icp_profile", "channels"
    family_error = _validate_query_families(data)
    if family_error:
        return "malformed_icp_profile", family_error
    offer_error = _validate_offers(data)
    if offer_error:
        return "malformed_icp_profile", offer_error
    label_error = display_label_error(data, "display_name", "label")
    if label_error:
        return "malformed_icp_profile", label_error
    return "ok", None


def _validate_suppression(data, bot_id, tenant_id=None):
    if data.get("version") != 1:
        return "malformed_suppression_list", "version"
    owned, key = _lane_owns_file(data, bot_id, tenant_id, "malformed_suppression_list")
    if owned != "ok":
        return owned, key
    for key in ("customer", "reason", "updated"):
        if not _nonempty_str(data.get(key)):
            return "malformed_suppression_list", key
    if not _str_list(data.get("organizations")):
        return "malformed_suppression_list", "organizations"
    if "notes" in data and not isinstance(data["notes"], str):
        return "malformed_suppression_list", "notes"
    return "ok", None


def load_bot_profile(bot_id, *, directory=None, config=None, tenant_id=None, bot=None):
    """Load this lane's ICP/suppression files. Never raises; never logs file bodies.

    Isolation is by bot id (and tenant when the file names one). Files whose
    `bot_ids` list any other bot are skipped, not merged. Only one folder is
    read: a per-bot `icp_dir`, or `<root>/<bot_id>/`.
    """
    label = bot_id if isinstance(bot_id, str) else ""
    absent = BotIcpProfile(bot_id=label, status="absent")
    if not _valid_bot_id(bot_id):
        return absent
    try:
        folder = resolve_lane_folder(bot_id, directory=directory, config=config, bot=bot)
        if folder.exists() and not folder.is_dir():
            _fail_closed_log(bot_id, "unreadable_icp_dir")
            return BotIcpProfile(bot_id=bot_id, status="error", error="unreadable_icp_dir")
        if not folder.exists():
            lane = bot.get("icp_dir") if isinstance(bot, dict) else None
            if not (isinstance(lane, str) and lane.strip()):
                root = resolve_icp_dir(directory, config)
                if root.exists() and not root.is_dir():
                    _fail_closed_log(bot_id, "unreadable_icp_dir")
                    return BotIcpProfile(bot_id=bot_id, status="error", error="unreadable_icp_dir")
            return absent
        icp_files = sorted(path for path in folder.glob("*.icp.json") if path.is_file())
        suppression_files = sorted(
            path for path in folder.glob("*.suppression.json") if path.is_file()
        )
        if not icp_files and not suppression_files:
            return absent
        icp_data = None
        customer = None
        organizations = []
        seen = set()
        for path in icp_files:
            parsed = _read_json(path)
            if parsed is None:
                _fail_closed_log(bot_id, "malformed_icp_profile")
                return BotIcpProfile(bot_id=bot_id, status="error", error="malformed_icp_profile")
            check, key = _validate_icp(parsed, bot_id, tenant_id)
            if check == "skip":
                continue
            if check != "ok":
                _fail_closed_log(bot_id, check, key)
                return BotIcpProfile(bot_id=bot_id, status="error", error=check)
            icp_data = parsed
            customer = parsed["customer"].strip()
            break
        for path in suppression_files:
            parsed = _read_json(path)
            if parsed is None:
                _fail_closed_log(bot_id, "malformed_suppression_list")
                return BotIcpProfile(
                    bot_id=bot_id, status="error", error="malformed_suppression_list"
                )
            check, key = _validate_suppression(parsed, bot_id, tenant_id)
            if check == "skip":
                continue
            if check != "ok":
                _fail_closed_log(bot_id, check, key)
                return BotIcpProfile(bot_id=bot_id, status="error", error=check)
            if customer is None:
                customer = parsed["customer"].strip()
            for organization in parsed["organizations"]:
                if not organization.strip() or organization in seen:
                    continue
                seen.add(organization)
                organizations.append(organization)
                if len(organizations) >= 2000:
                    break
        if icp_data is None and not organizations and customer is None:
            return absent
        return BotIcpProfile(
            bot_id=bot_id,
            loaded=icp_data is not None,
            status="ok",
            customer=customer,
            icp=icp_data,
            organizations=tuple(organizations),
        )
    except (OSError, TypeError, ValueError):
        _fail_closed_log(bot_id, "malformed_icp_profile")
        return BotIcpProfile(bot_id=bot_id, status="error", error="malformed_icp_profile")
