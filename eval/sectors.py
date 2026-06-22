"""Ticker -> sector map for the thematic-sector eval questions.

No structured sector/industry data exists anywhere in the corpus or the SQLite
DB — `edgar_corpus/manifest.json` names the six sectors only in prose. So this
hardcoded map is the source of truth. Sectors mirror the manifest description:
technology, financial-services, healthcare, consumer, energy, industrial.

A thematic question samples N companies from one sector (same Item), so the
question can be phrased about the sector ("the major pharmaceutical companies")
without naming the individual companies. Sectors with fewer than the thematic
minimum (energy has only CVX + XOM) simply never produce a tuple.
"""

from __future__ import annotations

# Telecom (T, VZ) and media platforms (GOOG, META) are folded into technology;
# Tesla and the media/retail names sit in consumer. Coarse on purpose — the
# only requirement is that companies in a sector share comparable sector-wide
# risks/strategy for a coherent thematic question.
TICKER_SECTOR: dict[str, str] = {
    # technology & communications
    "AAPL": "technology", "ADBE": "technology", "AMD": "technology",
    "CRM": "technology", "CSCO": "technology", "GOOG": "technology",
    "IBM": "technology", "INTC": "technology", "META": "technology",
    "MSFT": "technology", "NVDA": "technology", "ORCL": "technology",
    "T": "technology", "VZ": "technology",
    # financial services
    "AXP": "financial-services", "BAC": "financial-services",
    "BLK": "financial-services", "BRK": "financial-services",
    "GS": "financial-services", "JPM": "financial-services",
    "MA": "financial-services", "MS": "financial-services",
    "V": "financial-services",
    # healthcare
    "ABBV": "healthcare", "JNJ": "healthcare", "LLY": "healthcare",
    "MRK": "healthcare", "PFE": "healthcare", "TMO": "healthcare",
    "UNH": "healthcare",
    # consumer
    "AMZN": "consumer", "CMCSA": "consumer", "COST": "consumer",
    "DIS": "consumer", "HD": "consumer", "KO": "consumer", "MCD": "consumer",
    "NFLX": "consumer", "NKE": "consumer", "PEP": "consumer", "PG": "consumer",
    "SBUX": "consumer", "TGT": "consumer", "TSLA": "consumer", "WMT": "consumer",
    # energy (only 2 — never reaches the thematic minimum)
    "CVX": "energy", "XOM": "energy",
    # industrial
    "BA": "industrial", "CAT": "industrial", "DE": "industrial",
    "GE": "industrial", "LMT": "industrial", "RTX": "industrial",
    "UPS": "industrial",
}

# Human-readable phrasing injected into the thematic prompt.
SECTOR_LABEL: dict[str, str] = {
    "technology": "technology",
    "financial-services": "financial services",
    "healthcare": "healthcare",
    "consumer": "consumer",
    "energy": "energy",
    "industrial": "industrial",
}


def sector_of(ticker: str) -> str | None:
    return TICKER_SECTOR.get(ticker)
