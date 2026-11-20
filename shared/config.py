"""Shared settings. The whole team uses these values; do not change them."""

MODEL_NAME = "Qwen/Qwen3-0.6B"   # frozen teacher model
DATASET = "emozilla/pg19"
DATA_DIR = "data"                # default input/output folder
WINDOW = 2048                    # window length in tokens
LAYERS = [2, 14, 26]             # early, middle, late
K = 32                           # top-k
SEED = 464                       # all random choices are derived from this seed

# Book selection
N_TRAIN_BOOKS = 100
TRAIN_SHARDS = 3                 # PG-19 train has 23 parquet files (11 GB); 3 random ones are used
N_TEST_WINDOWS = 50              # 50 of the 100 test books give test windows,
N_PASSKEY_BOOKS = 50             # the other 50 give passkey filler text

# Windowing
SKIP_FRAC = 0.25                 # skip the first and last 25% of each book
CHUNK_CHARS = 2049 * 12          # characters tokenized per window
EST_CHARS_PER_TOKEN = 6          # rough estimate used to pick the start

# Fixed query lists
N_QUERIES = 64                   # queries per validation/test window
MIN_QUERY_POS = 64               # no queries from the first 64 positions

# Passkey
PASSKEY_DEPTHS = [10, 30, 50, 70, 90]   # percent
PASSKEY_PER_DEPTH = 10
NEEDLE_TEMPLATE = " The pass key is {key}. Remember it."
QUESTION = "\nWhat is the pass key? The pass key is"
