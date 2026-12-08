
def predict_waste(image_path):

    # Open and resize the uploaded image
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    # Prepare image for AI prediction
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    # Run direct model inference
    predictions = model(image_array, training=False).numpy()[0]

    # Find the highest prediction
    best_index = int(np.argmax(predictions))

    best_class = class_names[best_index]

    confidence = float(predictions[best_index]) * 100

    # Calculate scores for all six categories
    class_scores = []

    for i, score in enumerate(predictions):

        class_scores.append({
            "class": class_names[i].capitalize(),
            "score": round(float(score) * 100, 2)
        })

    class_scores.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return (
        best_class.capitalize(),
        round(confidence, 2),
        class_scores
    )
    
