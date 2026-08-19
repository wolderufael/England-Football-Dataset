"""Canonical English club names so Elo, form, and H2H join across seasons."""

from __future__ import annotations

import re
import unicodedata

# Normalized key (lowercase, no FC/AFC punctuation) -> display name.
TEAM_ALIASES: dict[str, str] = {
    "arsenal": "Arsenal",
    "aston villa": "Aston Villa",
    "barnsley": "Barnsley",
    "birmingham": "Birmingham City",
    "birmingham city": "Birmingham City",
    "blackburn": "Blackburn Rovers",
    "blackburn rovers": "Blackburn Rovers",
    "blackpool": "Blackpool",
    "bolton": "Bolton Wanderers",
    "bolton wanderers": "Bolton Wanderers",
    "bournemouth": "Bournemouth",
    "afc bournemouth": "Bournemouth",
    "bradford": "Bradford City",
    "bradford city": "Bradford City",
    "brentford": "Brentford",
    "brighton": "Brighton & Hove Albion",
    "brighton hove albion": "Brighton & Hove Albion",
    "brighton and hove albion": "Brighton & Hove Albion",
    "bristol city": "Bristol City",
    "bristol rovers": "Bristol Rovers",
    "burnley": "Burnley",
    "burton": "Burton Albion",
    "burton albion": "Burton Albion",
    "bury": "Bury",
    "cardiff": "Cardiff City",
    "cardiff city": "Cardiff City",
    "charlton": "Charlton Athletic",
    "charlton athletic": "Charlton Athletic",
    "chelsea": "Chelsea",
    "coventry": "Coventry City",
    "coventry city": "Coventry City",
    "crystal palace": "Crystal Palace",
    "palace": "Crystal Palace",
    "derby": "Derby County",
    "derby county": "Derby County",
    "everton": "Everton",
    "fulham": "Fulham",
    "huddersfield": "Huddersfield Town",
    "huddersfield town": "Huddersfield Town",
    "hull": "Hull City",
    "hull city": "Hull City",
    "ipswich": "Ipswich Town",
    "ipswich town": "Ipswich Town",
    "leeds": "Leeds United",
    "leeds utd": "Leeds United",
    "leeds united": "Leeds United",
    "leicester": "Leicester City",
    "leicester city": "Leicester City",
    "liverpool": "Liverpool",
    "luton": "Luton Town",
    "luton town": "Luton Town",
    "man city": "Manchester City",
    "mancity": "Manchester City",
    "manchester city": "Manchester City",
    "man utd": "Manchester United",
    "man united": "Manchester United",
    "manu": "Manchester United",
    "manchester utd": "Manchester United",
    "manchester united": "Manchester United",
    "middlesbrough": "Middlesbrough",
    "boro": "Middlesbrough",
    "millwall": "Millwall",
    "mk dons": "Milton Keynes Dons",
    "milton keynes dons": "Milton Keynes Dons",
    "newcastle": "Newcastle United",
    "newcastle utd": "Newcastle United",
    "newcastle united": "Newcastle United",
    "norwich": "Norwich City",
    "norwich city": "Norwich City",
    "nottingham forest": "Nottingham Forest",
    "nottm forest": "Nottingham Forest",
    "nott m forest": "Nottingham Forest",
    "notts county": "Notts County",
    "notts co": "Notts County",
    "oldham": "Oldham Athletic",
    "oldham athletic": "Oldham Athletic",
    "oxford": "Oxford United",
    "oxford utd": "Oxford United",
    "oxford united": "Oxford United",
    "peterborough": "Peterborough United",
    "peterboro": "Peterborough United",
    "peterborough united": "Peterborough United",
    "plymouth": "Plymouth Argyle",
    "plymouth argyle": "Plymouth Argyle",
    "portsmouth": "Portsmouth",
    "pompey": "Portsmouth",
    "preston": "Preston North End",
    "preston north end": "Preston North End",
    "qpr": "Queens Park Rangers",
    "queens park rangers": "Queens Park Rangers",
    "reading": "Reading",
    "sheffield utd": "Sheffield United",
    "sheff utd": "Sheffield United",
    "sheffield united": "Sheffield United",
    "sheffield wed": "Sheffield Wednesday",
    "sheff wed": "Sheffield Wednesday",
    "sheffield wednesday": "Sheffield Wednesday",
    "southampton": "Southampton",
    "saints": "Southampton",
    "stoke": "Stoke City",
    "stoke city": "Stoke City",
    "sunderland": "Sunderland",
    "swansea": "Swansea City",
    "swansea city": "Swansea City",
    "swindon": "Swindon Town",
    "swindon town": "Swindon Town",
    "tottenham": "Tottenham Hotspur",
    "spurs": "Tottenham Hotspur",
    "tottenham hotspur": "Tottenham Hotspur",
    "tranmere": "Tranmere Rovers",
    "tranmere rovers": "Tranmere Rovers",
    "watford": "Watford",
    "west brom": "West Bromwich Albion",
    "wba": "West Bromwich Albion",
    "west bromwich albion": "West Bromwich Albion",
    "west ham": "West Ham United",
    "west ham united": "West Ham United",
    "wigan": "Wigan Athletic",
    "wigan athletic": "Wigan Athletic",
    "wimbledon": "Wimbledon",
    "afc wimbledon": "AFC Wimbledon",
    "wolves": "Wolverhampton Wanderers",
    "wolverhampton": "Wolverhampton Wanderers",
    "wolverhampton wanderers": "Wolverhampton Wanderers",
    "wycombe": "Wycombe Wanderers",
    "wycombe wanderers": "Wycombe Wanderers",
    "yeovil": "Yeovil Town",
    "yeovil town": "Yeovil Town",
    "crewe": "Crewe Alexandra",
    "crewe alexandra": "Crewe Alexandra",
    "grimsby": "Grimsby Town",
    "grimsby town": "Grimsby Town",
    "stockport": "Stockport County",
    "stockport county": "Stockport County",
    "wrexham": "Wrexham",
    "rotherham": "Rotherham United",
    "rotherham united": "Rotherham United",
    "barnsley": "Barnsley",
    "doncaster": "Doncaster Rovers",
    "doncaster rovers": "Doncaster Rovers",
    "gillingham": "Gillingham",
    "leyton orient": "Leyton Orient",
    "orient": "Leyton Orient",
    "port vale": "Port Vale",
    "shrewsbury": "Shrewsbury Town",
    "shrewsbury town": "Shrewsbury Town",
    "exeter": "Exeter City",
    "exeter city": "Exeter City",
    "lincoln": "Lincoln City",
    "lincoln city": "Lincoln City",
    "cambridge": "Cambridge United",
    "cambridge utd": "Cambridge United",
    "cambridge united": "Cambridge United",
    "cheltenham": "Cheltenham Town",
    "cheltenham town": "Cheltenham Town",
    "colchester": "Colchester United",
    "colchester utd": "Colchester United",
    "colchester united": "Colchester United",
    "crawley": "Crawley Town",
    "crawley town": "Crawley Town",
    "fleetwood": "Fleetwood Town",
    "fleetwood town": "Fleetwood Town",
    "northampton": "Northampton Town",
    "northampton town": "Northampton Town",
    "stevenage": "Stevenage",
    "walsall": "Walsall",
    "carlisle": "Carlisle United",
    "carlisle united": "Carlisle United",
    "morecambe": "Morecambe",
    "newport": "Newport County",
    "newport county": "Newport County",
    "salford": "Salford City",
    "salford city": "Salford City",
    "sutton": "Sutton United",
    "sutton united": "Sutton United",
    "harrogate": "Harrogate Town",
    "harrogate town": "Harrogate Town",
    "barrow": "Barrow",
    "bradford pa": "Bradford Park Avenue",
    "bradford park avenue": "Bradford Park Avenue",
    "halifax": "Halifax Town",
    "halifax town": "Halifax Town",
    "macclesfield": "Macclesfield Town",
    "macclesfield town": "Macclesfield Town",
    "kidderminster": "Kidderminster Harriers",
    "kidderminster harriers": "Kidderminster Harriers",
    "forest green": "Forest Green Rovers",
    "forest green rovers": "Forest Green Rovers",
    "accrington": "Accrington Stanley",
    "accrington stanley": "Accrington Stanley",
    "mansfield": "Mansfield Town",
    "mansfield town": "Mansfield Town",
}

_FC_TOKEN = re.compile(r"\b(?:a\.?f\.?c\.?|f\.?c\.?)\b", re.IGNORECASE)
_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_WS = re.compile(r"\s+")
_AFC_WIMBLEDON = re.compile(r"\bafc\s+wimbledon\b", re.IGNORECASE)


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def normalize_key(name: str) -> str:
    """Collapse spelling variants into a lookup key."""
    raw = (name or "").strip()
    if not raw:
        return ""
    if _AFC_WIMBLEDON.search(raw):
        return "afc wimbledon"
    text = _ascii(raw).lower().replace("&", " and ")
    text = _FC_TOKEN.sub(" ", text)
    text = _NON_ALNUM.sub(" ", text)
    return _WS.sub(" ", text).strip()


def _title_name(key: str) -> str:
    parts = []
    for i, token in enumerate(key.split()):
        if token in {"and", "of"} and i > 0:
            parts.append(token)
        else:
            parts.append(token.capitalize())
    name = " ".join(parts)
    return name.replace(" And ", " & ")


def canonicalize_team(name: str) -> str:
    """Return the canonical club name used across the pipeline."""
    key = normalize_key(name)
    if not key:
        return (name or "").strip()
    if key in TEAM_ALIASES:
        return TEAM_ALIASES[key]
    return _title_name(key)
