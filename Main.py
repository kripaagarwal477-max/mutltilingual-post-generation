
import streamlit as st
from transformers import pipeline
import re
import numpy as np
import librosa

# --- CONFIG & MODEL LOADING ---

# Set page config
st.set_page_config(
    page_title="AI LinkedIn Assistant Prototype",
    page_icon="🚀",
    layout="wide"
)

# Load models with caching to prevent reloading on every interaction
@st.cache_resource
def load_models():
    """Loads all required Hugging Face pipelines."""
    # 1. ASR (Whisper)
    asr_pipeline = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-base"
    )

    # 2. Translation (Hindi to English)
    translator_pipeline = pipeline(
        "translation",
        model="Helsinki-NLP/opus-mt-hi-en"
    )

    # 3. Content Generation (Using GPT-2 as a placeholder for Llama/Mistral)
    generator_pipeline = pipeline(
        "text-generation",
        model="gpt2"
    )

    # 4. Sentiment Analysis (A good 3-class model: positive, negative, neutral)
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest"
    )
    return asr_pipeline, translator_pipeline, generator_pipeline, sentiment_pipeline

with st.spinner("Loading AI models... This may take a moment."):
    ASR, TRANSLATOR, GENERATOR, SENTIMENT = load_models()

# --- HELPER FUNCTIONS ---

def generate_hashtags(text):
    """A simple helper to suggest hashtags from the post body."""
    # Find words longer than 4 chars, not common words
    words = set(re.findall(r"\b\w{5,15}\b", text.lower()))
    common_words = {'this', 'that', 'with', 'from', 'about', 'linkedin', 'professional'}
    keywords = [word for word in words if word not in common_words]

    # Suggest up to 5 hashtags
    hashtags = ["#" + re.sub(r'[^\w]', '', kw) for kw in keywords[:5]]
    return ", ".join(hashtags)

def classify_constructive(comment_text):
    """
    Custom classifier for Feature 3: Identify constructive feedback.
    This goes beyond simple polarity.
    """
    comment_lower = comment_text.lower()

    # Keywords that suggest a recommendation or feedback
    constructive_keywords = [
        'suggest', 'recommend', 'improve', 'consider', 'what if',
        'idea', 'feedback', 'add', 'feature', 'could be', 'better if'
    ]

    # Check if any keyword is present
    if any(keyword in comment_lower for keyword in constructive_keywords):
        return True
    return False

# --- UI LAYOUT ---

st.title("🚀 AI LinkedIn Assistant Prototype")
st.markdown("This app demonstrates the core features of your project plan using pre-trained models.")

# Create tabs for each feature
tab1, tab2, tab3 = st.tabs([
    "🎙️ 1. Speech & Text Understanding (Feature 1)",
    "✍️ 2. Content Generation (Feature 2 & RAG)",
    "📊 3. Comment Analyzer (Feature 3 & 4)"
])


# --- TAB 1: SPEECH & TEXT UNDERSTANDING ---
with tab1:
    st.header("Multilingual Speech & Text Understanding")
    st.write("Upload an audio file (e.g., MP3, WAV, M4A) in English or Hindi.")

    audio_file = st.file_uploader("Upload Audio", type=["mp3", "wav", "m4a"])

    if audio_file:
        st.audio(audio_file)

        # Process the audio
        if st.button("Transcribe Audio"):
            with st.spinner("Transcribing... This may take time for large files."):
                try:
                    # Read file and resample for Whisper
                    audio_bytes = audio_file.read()
                    # Use librosa to load and resample
                    audio, sr = librosa.load(audio_file, sr=16000)

                    # Run ASR pipeline
                    transcription = ASR(audio)["text"]

                    st.subheader("Transcription:")
                    st.text_area("Full Text", transcription, height=150)
                    st.session_state.transcription = transcription

                except Exception as e:
                    st.error(f"Error processing audio: {e}")
                    st.error("Please ensure FFmpeg is installed on your system if you see a file-related error.")

        # Check for translation
        if 'transcription' in st.session_state and st.session_state.transcription:
            if st.button("Translate to English (if Hindi)"):
                with st.spinner("Translating..."):
                    try:
                        # Run Translation pipeline
                        translation = TRANSLATOR(st.session_state.transcription)[0]['translation_text']
                        st.subheader("English Translation:")
                        st.text_area("Translated Text", translation, height=150)
                    except Exception as e:
                        st.error(f"Error during translation: {e}")


# --- TAB 2: CONTENT GENERATION ---
with tab2:
    st.header("LinkedIn Post Generator (with RAG)")
    st.write("This uses a 'Context-Augmented' approach to simulate RAG.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Provide Context (RAG)")
        context = st.text_area(
            "Paste an article, notes, or project summary here:",
            height=250,
            placeholder="e.g., Our new project, 'Apollo', just launched. It uses AI to optimize supply chains, reducing costs by 20%..."
        )

    with col2:
        st.subheader("2. Define the Post")
        topic = st.text_input(
            "Main Topic/Prompt:",
            "Write a post about our new 'Apollo' project launch"
        )
        tone = st.selectbox(
            "Select Tone:",
            ["Professional", "Enthusiastic", "Informative", "Casual"]
        )

        if st.button("Generate Post"):
            if not topic:
                st.error("Please provide a main topic/prompt.")
            else:
                with st.spinner("Drafting your post..."):
                    # Combine context and prompt (This is the RAG part)
                    full_prompt = f"""
                    Context: {context}

                    Task: Write a {tone} LinkedIn post about the following topic: {topic}. The post should be engaging, well-structured, and ready for maximum reach.

                    Post:
                    """

                    try:
                        # Generate text
                        generated = GENERATOR(
                            full_prompt,
                            max_length=300,
                            num_return_sequences=1,
                            pad_token_id=GENERATOR.tokenizer.eos_token_id
                        )[0]['generated_text']

                        # Clean the output (gpt2 includes the prompt)
                        post_body = generated.split("Post:")[1].strip()

                        st.subheader("Generated Post Draft")
                        st.text_area("Draft", post_body, height=250)

                        # Feature 4: Explainable & Actionable Insights
                        st.subheader("Actionable Insights")
                        hashtags = generate_hashtags(post_body)
                        st.text_input("Suggested Hashtags", value=hashtags)
                        st.text_input("Analyzed Tone", value=tone)

                    except Exception as e:
                        st.error(f"Error during generation: {e}")


# --- TAB 3: COMMENT ANALYZER ---
with tab3:
    st.header("Advanced Sentiment & Feedback Analysis")
    st.write("This tool identifies Positive, Negative, and **Constructive Feedback** (Feature 3).")

    comment = st.text_area(
        "Paste a comment here:",
        placeholder="Great post! Have you considered adding a feature for exporting reports?"
    )

    if st.button("Analyze Comment"):
        if comment:
            with st.spinner("Analyzing..."):
                try:
                    # 1. Get base sentiment
                    sentiment_result = SENTIMENT(comment)[0]
                    base_label = sentiment_result['label']
                    confidence = sentiment_result['score']

                    # 2. Check for constructive content (Custom Classifier)
                    is_constructive = classify_constructive(comment)

                    st.subheader("Analysis Results (Feature 4)")

                    # Determine final category
                    if is_constructive:
                        final_label = "Constructive Feedback"
                        emoji = "💡"
                    elif base_label == 'LABEL_2' or base_label == 'POSITIVE':
                        final_label = "Positive"
                        emoji = "😊"
                    elif base_label == 'LABEL_0' or base_label == 'NEGATIVE':
                        final_label = "Negative"
                        emoji = "😞"
                    else: # LABEL_1 or NEUTRAL
                        final_label = "Neutral"
                        emoji = "😐"

                    # Display metrics
                    col1, col2 = st.columns(2)
                    col1.metric("Final Category", f"{final_label} {emoji}")
                    col2.metric("Confidence", f"{confidence*100:.1f}%")

                    st.write("---")
                    st.subheader("Explainable Insights")
                    st.json({
                        "Category Breakdown": {
                            "Final Label": final_label,
                            "Base Sentiment": base_label.replace("LABEL_2", "Positive").replace("LABEL_1", "Neutral").replace("LABEL_0", "Negative"),
                            "Is Constructive?": is_constructive,
                            "Confidence Score": confidence
                        },
                        "Raw Model Output": sentiment_result
                    })

                except Exception as e:
                    st.error(f"Error during analysis: {e}")
        else:
            st.warning("Please enter a comment to analyze.")