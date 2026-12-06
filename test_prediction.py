from ml.predict import predict_message

message = "Congratulations! You won a free lottery. Click here to claim your prize."

result = predict_message(message)

print("\nFraudShield-AI Result:")
print(result)