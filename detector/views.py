from django.shortcuts import render
from django.http import JsonResponse
from ml.predict import predict_message
from ml.database import detection_collection
from datetime import datetime, timezone
import json
from datetime import datetime, timezone, timedelta


# STEP 1: Homepage
def home(request):
    return render(request, "detector/home.html")


# STEP 2: Analyze SMS messages
def analyze_message(request):

    if request.method != "POST":
        return JsonResponse(
            {"error": "Invalid request"},
            status=400
        )

    message = request.POST.get("message", "").strip()

    if not message:
        return JsonResponse({
            "prediction": "Invalid",
            "risk_level": "Unknown",
            "risk_score": 0,
            "message": "Please enter a message."
        })

    try:
        # Analyze message using ML model
        result = predict_message(message)

        # Prepare detection history
        record = {
            "message": message,
            "prediction": result["prediction"],
            "risk_level": result["risk_level"],
            "risk_score": result["risk_score"],
            "created_at": datetime.now(timezone.utc)
        }

        # Save detection history to MongoDB
        try:
            detection_collection.insert_one(record)
            result["database_status"] = "Saved"

        except Exception as db_error:
            print("Database Error:", db_error)
            result["database_status"] = "Not saved"

        # Return result to frontend
        return JsonResponse(result)

    except Exception as e:
        print("Prediction Error:", e)

        return JsonResponse({
            "error": "Unable to analyze message."
        }, status=500)


# STEP 3: Detection History Dashboard
def detection_history(request):

    try:
        # Fetch latest 100 detection records
        records = list(
            detection_collection.find().sort(
                "created_at", -1
            ).limit(100)
        )

        # Total statistics
        total_scans = detection_collection.count_documents({})

        scam_count = detection_collection.count_documents({
            "prediction": "spam"
        })

        safe_count = detection_collection.count_documents({
            "prediction": "ham"
        })

        high_risk_count = detection_collection.count_documents({
            "risk_level": "High"
        })

        # Risk distribution
        low_risk = detection_collection.count_documents({
            "risk_level": "Low"
        })

        medium_risk = detection_collection.count_documents({
            "risk_level": "Medium"
        })

        high_risk = detection_collection.count_documents({
            "risk_level": "High"
        })

        # Daily activity for the last 7 days
        seven_days_ago = datetime.now(timezone.utc) - timedelta(days=6)

        daily_pipeline = [
            {
                "$match": {
                    "created_at": {"$gte": seven_days_ago}
                }
            },
            {
                "$group": {
                    "_id": {
                        "$dateToString": {
                            "format": "%Y-%m-%d",
                            "date": "$created_at",
                            "timezone": "UTC"
                        }
                    },
                    "count": {"$sum": 1}
                }
            },
            {
                "$sort": {"_id": 1}
            }
        ]

        daily_results = list(
            detection_collection.aggregate(daily_pipeline)
        )

        daily_data = {
            item["_id"]: item["count"]
            for item in daily_results
        }

        dates = [
            (seven_days_ago + timedelta(days=i)).strftime("%Y-%m-%d")
            for i in range(7)
        ]

        daily_counts = [
            daily_data.get(date, 0)
            for date in dates
        ]

        # Dashboard context
        context = {
            "records": records,
            "total_scans": total_scans,
            "scam_count": scam_count,
            "safe_count": safe_count,
            "high_risk_count": high_risk_count,

            "scam_chart": json.dumps([
                scam_count,
                safe_count
            ]),

            "risk_chart": json.dumps([
                low_risk,
                medium_risk,
                high_risk
            ]),

            "daily_labels": json.dumps(dates),
            "daily_counts": json.dumps(daily_counts),
        }

        return render(
            request,
            "detector/history.html",
            context
        )

    except Exception as e:
        print("History Error:", e)

        return render(
            request,
            "detector/history.html",
            {"error": "Unable to load detection history."}
        )