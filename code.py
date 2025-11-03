import spacy
import pandas as pd
from spacy.training import Example
import random

def load_twitter_dataset(file_path="twitter_emotions.xlsx"):
    #Load and prepare the Twitter emotions dataset
    # Load the Excel file
    df = pd.read_excel(file_path)

    # Extract text and emotion columns
    texts = df['Emotion'].astype(str).tolist()
    emotions = df['Type of emotion'].tolist()

    # Get unique emotion labels
    unique_emotions = sorted(df['Type of emotion'].unique())

    # Create training data in spaCy format
    training_data = []
    for text, emotion in zip(texts, emotions):
        if text and text != 'nan':
            # Create one-hot encoding for emotions
            cats = {e: 1.0 if e == emotion else 0.0 for e in unique_emotions}
            training_data.append((text, {"cats": cats}))

    return training_data, unique_emotions

def create_emotion_model():
    #Create and train emotion detection model with the dataset
    print("Loading Twitter emotions dataset...")

    # Load your dataset
    training_data, emotions = load_twitter_dataset("twitter_emotions.xlsx")

    print(f"Dataset loaded: {len(training_data)} tweets")
    print(f"Emotions: {emotions}")

    # Create spaCy model
    try:
        nlp = spacy.load("en_core_web_sm")
    except:
        nlp = spacy.blank("en")

    # Add text categorizer
    if "textcat" not in nlp.pipe_names:
        textcat = nlp.add_pipe("textcat")

    # Add emotion labels
    for emotion in emotions:
        textcat.add_label(emotion)

    # Train the model
    print("Training model...")
    nlp.begin_training()

    for i in range(20):  # 20 training iterations
        random.shuffle(training_data)
        losses = {}

        # Create training examples
        examples = []
        batch_size = 50  # Process in smaller batches

        for j in range(0, len(training_data), batch_size):
            batch = training_data[j:j+batch_size]
            batch_examples = []

            for text, annotations in batch:
                try:
                    doc = nlp.make_doc(text)
                    example = Example.from_dict(doc, annotations)
                    batch_examples.append(example)
                except:
                    continue  # Skip problematic examples

            if batch_examples:
                nlp.update(batch_examples, losses=losses)

        if i % 5 == 0:
            print(f"Iteration {i}, Loss: {losses.get('textcat', 0):.4f}")

    print("Training completed!")
    return nlp, emotions

def predict_emotion(nlp, text):
    #Predict emotion for text
    doc = nlp(text)
    scores = doc.cats
    predicted_emotion = max(scores, key=scores.get)
    confidence = scores[predicted_emotion]
    return predicted_emotion, confidence

def main():
    #Main emotion detection application
    print("🎭 Twitter Emotion Detection")
    print("=" * 100)

    # Create model with your dataset
    nlp, emotions = create_emotion_model()

    print(f"\nModel ready! Emotions detected: {emotions}")
    print("=" * 100)

    while True:
        # Get user input in requested format
        user_input = input("\nEnter the sentence/Emotion: ").strip()

        if user_input.lower() == 'quit':
            print("👋 Goodbye!")
            break

        if user_input:
            try:
                emotion, confidence = predict_emotion(nlp, user_input)
                # Output in requested format
                print(f"predicted emotion is: {emotion}")
                print(f"Confidence: {confidence:.1%}")
            except Exception as e:
                print(f"Error: {e}")

if __name__ == "__main__":
    main()
