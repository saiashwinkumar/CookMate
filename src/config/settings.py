import json
import os
from pathlib import Path

from dotenv import load_dotenv

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env", override=False, interpolate=False)

DATA_DIR = BASE_DIR / "data"
SESSION_DB_PATH = DATA_DIR / "cookmate_sessions.sqlite"
ACTIVE_RECIPE_CATALOG = "india_200"
INDIA_RECIPE_COLLECTION = "cookmate_india_catalog_v1"
INDIA_TIPS_COLLECTION = "cookmate_india_recipe_tips_v1"
INDIA_CACHE_PATH = DATA_DIR / "india_catalog"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"
RAW_RECIPES_PATH = RAW_DIR / "wikibooks_raw.json"
PROCESSED_RECIPES_PATH = PROCESSED_DIR / "wikibooks_processed.json"
STRUCTURED_RECIPES_PATH = PROCESSED_DIR / "structured_recipes.json"
SUBSTITUTIONS_PATH = REFERENCE_DIR / "substitutions.json"

PROMPTS_DIR = BASE_DIR / "src" / "prompts"
SKILLS_DIR = BASE_DIR / "src" / "skills"


# ============================================================
# INGESTION CONFIGURATION
# ============================================================

API_URL = "https://en.wikibooks.org/w/api.php"

HEADERS = {"User-Agent": "CookMate/0.1 (https://github.com/saiashwinkumar)"}

REQUEST_TIMEOUT = 30
REQUEST_INTERVAL = 1
CATEGORY_PAGE_SIZE = 500
RECIPE_CATEGORIES = ("Indian recipes", "South Indian recipes")
RECIPE_FETCH_LIMIT = None
TECHNIQUE_CATEGORY = "Cooking techniques"
TECHNIQUE_SAMPLE = ("Tempering", "Simmering", "Sautéing", "Browning", "Boiling Rice")
UNITOOLS_URL = "https://theunitools.com/data/unitools-recipes-v1.json"
BCCAMPUS_BOOK = "https://opentextbc.ca/modernpastryandplateddesserts/"
BCCAMPUS_XHTML = BCCAMPUS_BOOK + "open/download?type=xhtml"
# English prose usually averages roughly four characters per token.
SECTION_MIN_CHARS = 800
SECTION_MAX_CHARS = 1800


# ============================================================
# LLM CONFIGURATION
# ============================================================

PRIMARY_LLM_PROVIDER = os.getenv("PRIMARY_LLM_PROVIDER", "openai").lower()
LOCAL_LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b")
PRIMARY_LLM_MODEL = os.getenv(
    "PRIMARY_LLM_MODEL", LOCAL_LLM_MODEL if PRIMARY_LLM_PROVIDER == "ollama" else "gpt-5.4-mini"
)
FALLBACK_LLM_PROVIDER = os.getenv("FALLBACK_LLM_PROVIDER", "ollama").lower()
FALLBACK_LLM_MODEL = os.getenv("FALLBACK_LLM_MODEL", LOCAL_LLM_MODEL)
ENABLE_LLM_FALLBACK = os.getenv("ENABLE_LLM_FALLBACK", "true").lower() in {"1", "true", "yes"}
INGESTION_LLM_PROVIDER = os.getenv("INGESTION_LLM_PROVIDER", "ollama").lower()
INGESTION_LLM_MODEL = os.getenv(
    "INGESTION_LLM_MODEL", LOCAL_LLM_MODEL if INGESTION_LLM_PROVIDER == "ollama" else "gpt-5.4-mini"
)
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "1"))
if not 0 <= LLM_MAX_RETRIES <= 5 or not 0 < LLM_TIMEOUT < float("inf"):
    raise ValueError("Choose 0–5 LLM retries and a finite positive timeout.")
LLM_PRICING = json.loads(os.getenv("LLM_PRICING", "{}"))
LLM_MODEL = PRIMARY_LLM_MODEL

LLM_THINK = False
EXTRACTION_ATTEMPTS = 2
RECENT_MESSAGES = 6

GENERATION_OPTIONS = {"temperature": 0.2, "num_ctx": 4096}

EXTRACTION_OPTIONS = {"temperature": 0, "num_ctx": 16384}

PLANNER_OPTIONS = {"temperature": 0, "num_ctx": 8192}

SEARCH_OPTIONS = {"temperature": 0}


# Generate on selection only when explicitly enabled. Cached reports are always usable.
ENABLE_INSTRUCTION_TIPS = os.getenv("ENABLE_INSTRUCTION_TIPS", "false").lower() in {
    "1",
    "true",
    "yes",
}
ENABLE_RECIPE_ENRICHMENT = os.getenv("ENABLE_RECIPE_ENRICHMENT", "false").lower() in {
    "1",
    "true",
    "yes",
}
RECIPE_ENRICHMENT_CACHE = DATA_DIR / ".recipe_enrichment"
GUIDED_RECIPE_CACHE = DATA_DIR / ".guided_recipes"
RECIPE_ENRICHMENT_EVIDENCE_VERSION = os.getenv("RECIPE_ENRICHMENT_EVIDENCE_VERSION", "1")
ENRICHMENT_OPTIONS = {"temperature": 0, "num_ctx": 16384}


# ============================================================
# EMBEDDING CONFIGURATION
# ============================================================

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b")

EMBEDDING_BATCH_SIZE = 8


# ============================================================
# VECTOR DATABASE CONFIGURATION
# ============================================================

QDRANT_PATH = DATA_DIR / "qdrant"

# Historical ingestion/notebook collections. Runtime recipe retrieval uses the
# active RecipeCatalog.recipe_collection; these archives are never fallbacks.
RECIPE_COLLECTION = "wikibooks_recipes_v1"
RAG_RECIPE_COLLECTION = "cookmate_recipes_pilot_v1"
CULINARY_COLLECTION = "cookmate_knowledge_pilot_v1"

DISTANCE_METRIC = "Cosine"


# ============================================================
# RETRIEVAL CONFIGURATION
# ============================================================

RETRIEVAL_TOP_K = 5
RAG_SOURCE_COUNT = 3
SEARCH_CANDIDATE_LIMIT = 12


# ============================================================
# RECOMMENDATION CONFIGURATION
# ============================================================

RECOMMENDATION_COUNT = 4
DIVERSITY_THRESHOLD = 0.80
DIVERSITY_TOLERANCE = 0.05
MMR_RELEVANCE = 0.75
SIMILAR_RECIPE_COUNT = 2
SIMILAR_RECIPE_THRESHOLD = 0.5
