
from langgraph.store.memory import InMemoryStore
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()


############### InMemory store without embedding model concept ==================

# creating a inMemory store [RAM]
store = InMemoryStore()

# creating a namespace (folder) into ram
# created into tuple format
# users/u1
# users/u2
# users/ul1/profile
namespace = ("user", "u1")

# creating new memories using namespace
# required three things: namespace, unique-key, value
store.put(namespace, "1", {"data": "User likes pizza"})
store.put(namespace, "2", {"data": "User prefers dark mode"})


# creating a namespace (folder) into ram
# created into tuple format
# users/u1
# users/u2
# users/ul1/profile
namespace2 = ("user", "u2")

# creating new memories using namespace
# required three things: namespace, unique-key, value
store.put(namespace2, "1", {"data": "User likes pasta"})
store.put(namespace2, "2", {"data": "User prefers grid style navigation"})


# retrieving the memories by specific namespaces with unique key-name
# store.get(namespace, key)
fetched_memeories = store.get(namespace2, "2")
print(f"fetched_memeories: {fetched_memeories}")

# retrieving all the memories by specific namespaces including all unique key-name
# without using semantic searching concept
items = store.search(namespace)
for item in items:
    print(f"Showing Memories Data without Semantic: {item.value}")



############### InMemory store with embedding model concept ==================


# embedding model for semantic search inMemeory store
embedding_model = OpenAIEmbeddings(model='text-embedding-3-small')

# memory store object creating using embedding capability
store = InMemoryStore(index={'embed': embedding_model, 'dims':1536})

# namespace created in memory
namespace = ('users', "u1")

# adding memories into specific namespace
store.put(namespace, "1", {"data": "User prefers concise answers over long explanations"})
store.put(namespace, "2", {"data": "User likes examples in Python"})
store.put(namespace, "3", {"data": "User usually works late at night"})
store.put(namespace, "4", {"data": "User prefers dark mode in applications"})
store.put(namespace, "5", {"data": "User is learning machine learning"})
store.put(namespace, "6", {"data": "User dislikes overly theoretical explanations"})
store.put(namespace, "7", {"data": "User prefers step-by-step reasoning"})
store.put(namespace, "8", {"data": "User is based in India"})
store.put(namespace, "9", {"data": "User likes real-world analogies"})
store.put(namespace, "10", {"data": "User prefers bullet points over paragraphs"})

# searching given query (embedding) against stored embedding namespace data from InMemory
items = store.search(namespace, query="what is the user currently learning", limit=1)
for item in items:
    print(f"Showing Memories Data with Semantic: {item.value}")


























