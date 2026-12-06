import os
from pymongo import MongoClient
from dotenv import load_dotenv

# Find project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables from .env
load_dotenv(os.path.join(BASE_DIR, ".env"))

# Get MongoDB connection string
MONGO_URI = os.getenv("MONGO_URI")

if not MONGO_URI:
    raise ValueError("MongoDB connection string not found!")

# Connect to MongoDB Atlas
client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=10000
)

# Select database
db = client["FraudShieldDB"]

# Select collection
detection_collection = db["detection_history"]


# Test database connection
def test_connection():
    try:
        client.admin.command("ping")
        print("MongoDB connected successfully!")
        return True

    except Exception as e:
        print("MongoDB connection failed:", e)
        return False