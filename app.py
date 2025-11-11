import streamlit as st
from bot import analyze_tracks, load_reference_stats  # your existing functions

st.title("MixBot Audio Analyzer 🎛️")

# Load reference stats
ref_list, ref_stats = load_reference_stats()

# File upload
uploaded_file = st.file_uploader("Upload your audio track", type=['wav','mp3','flac','m4a'])

if uploaded_file:
    # Save temporarily
    temp_path = f"temp_{uploaded_file.name}"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Play uploaded audio
    st.audio(temp_path)

    # Run analysis
    st.info("Analyzing your track, please wait...")
    results = analyze_tracks(temp_path, ref_stats, ref_list)

    # Display results
    for res in results:
        st.subheader(f"Suggestions for {res['file']}")
        for category, items in res['detailed_suggestions'].items():
            if not items:
                continue
            st.markdown(f"**{category}**")
            for item in items:
                st.write(item)
