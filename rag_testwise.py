import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

CSV_FILE = "testcases.csv"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "automotive_test_cases"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ============================================================
# 1. LOAD TESTRAIL DATA
# ============================================================

df = pd.read_csv(CSV_FILE)

# Normalize column names
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print("CSV columns:")
print(df.columns.tolist())

print(f"\nLoaded {len(df)} test cases")


# ============================================================
# 2. CREATE TEXT FOR EMBEDDING
# ============================================================

def create_embedding_text(row):
    """
    Create the semantic representation of a test case.

    These fields are useful for semantic similarity because
    they describe what the test actually tests.
    """

    return f"""
Subsystem:
{row['subsystem']}

Configuration:
{row['configuration']}

Title:
{row['title']}

Preconditions:
{row['preconditions']}

Description:
{row['description']}

Test Data:
{row['test_data']}

Expected Result:
{row['expected_result']}
""".strip()


documents = []

for _, row in df.iterrows():
    documents.append(create_embedding_text(row))


# ============================================================
# 3. LOAD EMBEDDING MODEL
# ============================================================

print("\nLoading embedding model...")

model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Embedding model loaded.")


# ============================================================
# 4. CREATE CHROMADB CLIENT
# ============================================================

client = chromadb.PersistentClient(
    path=CHROMA_PATH
)


# ============================================================
# 5. CREATE / GET COLLECTION
# ============================================================

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={
        "description": "Automotive TestRail test cases"
    }
)


# ============================================================
# 6. GENERATE EMBEDDINGS
# ============================================================

print("\nGenerating embeddings...")

embeddings = model.encode(
    documents,
    normalize_embeddings=True,
    show_progress_bar=True
).tolist()

print("Embeddings generated.")


# ============================================================
# 7. CREATE CHROMA METADATA
# ============================================================

metadatas = []

for _, row in df.iterrows():

    metadata = {
        "tc_id": str(row["tc_id"]),
        "configuration": str(row["configuration"]),
        "subsystem": str(row["subsystem"]),
        "priority": str(row["priority"]),
        "type": str(row["type"])
    }

    metadatas.append(metadata)


# ============================================================
# 8. CREATE UNIQUE IDS
# ============================================================

ids = df["tc_id"].astype(str).tolist()


# ============================================================
# 9. STORE DATA IN CHROMADB
# ============================================================

print("\nStoring test cases in ChromaDB...")

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)

print(
    f"Successfully indexed {collection.count()} test cases."
)


# ============================================================
# 10. RETRIEVAL FUNCTION
# ============================================================

def retrieve_test_cases(
    query,
    top_k=5,
    configuration=None,
    subsystem=None
):
    """
    Perform semantic search against ChromaDB.

    Optional:
        configuration -> metadata filter
        subsystem     -> metadata filter
    """

    # --------------------------------------------------------
    # Convert query to embedding
    # --------------------------------------------------------

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()


    # --------------------------------------------------------
    # Build metadata filters
    # --------------------------------------------------------

    filters = []

    if configuration:
        filters.append({
            "configuration": configuration
        })

    if subsystem:
        filters.append({
            "subsystem": subsystem
        })


    where = None

    if len(filters) == 1:

        where = filters[0]

    elif len(filters) > 1:

        where = {
            "$and": filters
        }


    # --------------------------------------------------------
    # Query ChromaDB
    # --------------------------------------------------------

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    return results


# ============================================================
# 11. PRINT RETRIEVAL RESULTS
# ============================================================

def print_results(results):

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    print("\n")
    print("=" * 80)
    print("RETRIEVED TEST CASES")
    print("=" * 80)

    for i in range(len(ids)):

        metadata = metadatas[i]

        print("\n" + "-" * 80)

        print(f"Rank          : {i + 1}")
        print(f"TC ID         : {metadata['tc_id']}")
        print(f"Configuration : {metadata['configuration']}")
        print(f"Subsystem     : {metadata['subsystem']}")
        print(f"Priority      : {metadata['priority']}")
        print(f"Type          : {metadata['type']}")
        print(f"Distance      : {distances[i]:.4f}")

        print("\nTest Case:")
        print(documents[i])


# ============================================================
# 12. INTERACTIVE SEARCH
# ============================================================

if __name__ == "__main__":

    print("\n")
    print("=" * 80)
    print("AUTOMOTIVE TEST CASE RAG")
    print("=" * 80)

    print("\nExample query:")
    print(
        "FOTA firmware update gets corrupted during transfer "
        "and system should rollback to previous firmware"
    )

    while True:

        print("\n" + "-" * 80)

        query = input(
            "\nEnter your query "
            "(type 'exit' to quit): "
        )

        if query.lower() == "exit":
            break


        # ----------------------------------------------------
        # Optional filters
        # ----------------------------------------------------

        configuration = input(
            "Configuration filter (press Enter to skip): "
        ).strip()

        subsystem = input(
            "Subsystem filter (press Enter to skip): "
        ).strip()


        if configuration == "":
            configuration = None

        if subsystem == "":
            subsystem = None


        # ----------------------------------------------------
        # Retrieve
        # ----------------------------------------------------

        results = retrieve_test_cases(
            query=query,
            top_k=5,
            configuration=configuration,
            subsystem=subsystem
        )


        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        print_results(results)