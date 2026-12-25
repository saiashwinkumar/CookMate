import os
from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"
SESSION_DB_PATH = DATA_DIR / "cookmate_sessions.sqlite"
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

LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b")

LLM_THINK = False
EXTRACTION_ATTEMPTS = 2
RECENT_MESSAGES = 6

GENERATION_OPTIONS = {"temperature": 0.2, "num_ctx": 4096}

EXTRACTION_OPTIONS = {"temperature": 0, "num_ctx": 16384}

PLANNER_OPTIONS = {"temperature": 0, "num_ctx": 8192}

SEARCH_OPTIONS = {"temperature": 0}


# ============================================================
# EMBEDDING CONFIGURATION
# ============================================================

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b")

EMBEDDING_BATCH_SIZE = 8


# ============================================================
# VECTOR DATABASE CONFIGURATION
# ============================================================

QDRANT_PATH = DATA_DIR / "qdrant"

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
