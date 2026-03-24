import tempfile
from pathlib import Path

import streamlit as st

from app.chunker import chunk_text_by_words
from app.llm_handler import generate_answer_ollama
from app.pdf_parser import extract_full_text
from app.retriever import create_retrieval_index, retrieve_top_chunks

# Configuration de la page
st.set_page_config(page_title="📚 RAG Assistant", layout="wide", initial_sidebar_state="expanded")

# CSS personnalisé pour améliorer l'esthétique
st.markdown(
    """
<style>
    .main-header {
        text-align: center;
        font-size: 3em;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        padding: 20px 0;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.1em;
        margin-bottom: 30px;
    }
    .answer-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 20px 0;
        font-size: 1.05em;
        line-height: 1.6;
    }
    .answer-box p {
        margin: 10px 0;
    }
    /* Support pour les formules mathématiques LaTeX */
    .answer-box .katex {
        font-size: 1.1em;
    }
    .answer-box .katex-display {
        margin: 15px 0;
        padding: 10px;
        background-color: rgba(100, 126, 234, 0.05);
        border-radius: 5px;
    }
    .source-score {
        color: #667eea;
        font-weight: bold;
    }
</style>
""",
    unsafe_allow_html=True,
)

# En-tête principal
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown('<div class="main-header">📚 RAG Student Assistant</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">💡 Posez des questions sur vos PDF '
        "avec augmentation par récupération</div>",
        unsafe_allow_html=True,
    )

st.divider()

# Sidebar pour les instructions
with st.sidebar:
    st.header("ℹ️ Guide d'utilisation")
    st.markdown(
        """
    **Étapes :**
    1. 📤 Téléchargez un PDF
    2. 🎯 Posez votre question
    3. ⚡ Attendez la génération
    4. 📖 Explorez les réponses et sources
    """
    )
    st.divider()
    st.markdown("**À propos :** Assistant IA local alimenté par Ollama")

# Section d'entrée
st.markdown("### 📝 Saisie")
col1, col2 = st.columns([1, 2], gap="medium")

with col1:
    st.markdown("**📤 Fichier PDF**")
    uploaded_file = st.file_uploader("Déposez un PDF", type="pdf", label_visibility="collapsed")

with col2:
    st.markdown("**🎯 Votre question**")
    question = st.text_input(
        "Votre question:",
        placeholder="Ex: Résumez ce document en 3 points clés",
        label_visibility="collapsed",
    )

st.divider()

# Traitement
if uploaded_file and question:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        # Barre de progression visuelles
        progress_container = st.container()
        with progress_container:
            col_status = st.columns(4)

            with col_status[0]:
                st.markdown("🔄 **PDF**")
            with col_status[1]:
                st.markdown("🔄 **Indexation**")
            with col_status[2]:
                st.markdown("🔄 **Recherche**")
            with col_status[3]:
                st.markdown("🔄 **IA**")

        # Extraction PDF
        with st.spinner("📖 Extraction du PDF..."):
            text = extract_full_text(tmp_path)

        if not text.strip():
            st.error("❌ Le PDF est vide ou illisible.")
        else:
            # Mise à jour statut
            col_status[0].markdown("✅ **PDF**")

            # Chunking et indexation
            with st.spinner("📚 Indexation en cours..."):
                chunks = chunk_text_by_words(text, chunk_size=120, overlap=20)
                index = create_retrieval_index(chunks)

            col_status[1].markdown("✅ **Indexation**")

            # Retrieval
            with st.spinner("🔍 Recherche des sources pertinentes..."):
                retrieved = retrieve_top_chunks(question, index, top_k=3)

            col_status[2].markdown("✅ **Recherche**")

            # Génération de réponse
            with st.spinner("🧠 Génération de la réponse IA..."):
                answer = generate_answer_ollama(question, retrieved, model_name="llama3.2")

            col_status[3].markdown("✅ **IA**")

            st.divider()

            # Affichage résultats
            st.markdown("### 📖 Résultats")

            # Réponse principale
            st.markdown("**💬 Réponse :**")

            # Conteneur pour la réponse avec support LaTeX/mathématiques
            with st.container():
                st.markdown(f'<div class="answer-box">', unsafe_allow_html=True)
                # Afficher la réponse en Markdown pour supporter:
                # - LaTeX inline: $equation$
                # - LaTeX bloc: $$equation$$
                # - Markdown standard
                st.write(answer)
                st.markdown("</div>", unsafe_allow_html=True)

            # Sources
            st.markdown("**📚 Sources utilisées :**")
            if retrieved:
                cols = st.columns(len(retrieved))
                for idx, (col, source) in enumerate(zip(cols, retrieved)):
                    with col:
                        score = source.get("score", 0.0)
                        chunk_preview = source.get("chunk", "")[:100]
                        st.markdown(
                            f"**Source {idx + 1}**  \n"
                            f'<span class="source-score">'
                            f"Score: {score:.1%}</span>  \n"
                            f"_{chunk_preview}..._",
                            unsafe_allow_html=True,
                        )
                        with st.expander("Voir le texte complet"):
                            st.write(source.get("chunk", ""))
            else:
                st.info("Aucune source trouvée.")

            # Statistiques
            st.divider()
            st.markdown("### 📊 Statistiques")
            stat_col1, stat_col2, stat_col3 = st.columns(3)

            with stat_col1:
                st.metric("📑 Chunks indexés", len(chunks))
            with stat_col2:
                st.metric("🎯 Sources récupérées", len(retrieved))
            with stat_col3:
                avg_score = (
                    sum(s.get("score", 0) for s in retrieved) / len(retrieved) if retrieved else 0
                )
                st.metric("⭐ Score moyen", f"{avg_score:.1%}")

            st.success("✅ Analyse terminée avec succès!")

    except Exception as e:
        st.error(f"❌ Erreur: {str(e)}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)
else:
    # Message quand rien n'est chargé
    if not uploaded_file and not question:
        st.info("👈 Commencez par télécharger un PDF et poser une question!")
