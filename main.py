import tempfile
from pathlib import Path

import streamlit as st

from app.config import CONFIG
from app.pipeline import answer_question_from_pdfs_ollama

# Configuration de la page
st.set_page_config(
    page_title="📚 RAG Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)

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
    st.markdown(
        '<div class="main-header">📚 RAG Student Assistant</div>',
        unsafe_allow_html=True,
    )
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
    st.caption(
        f"Modele: {CONFIG.ollama_chat_model} | "
        f"top_k={CONFIG.top_k} | "
        f"chunk={CONFIG.chunk_size}/{CONFIG.overlap}"
    )
    st.caption(
        "Retrieval: "
        + ("LangChain + Chroma" if CONFIG.use_langchain_chroma else "Custom cosine retriever")
    )
    retrieval_mode_label = st.radio(
        "Mode de retrieval",
        options=["LangChain + Chroma", "Custom cosine retriever"],
        index=0 if CONFIG.use_langchain_chroma else 1,
        horizontal=False,
    )
    use_langchain_chroma = retrieval_mode_label == "LangChain + Chroma"
    selected_model = st.text_input(
        "Modele Ollama (chat)",
        value=CONFIG.ollama_chat_model,
    )
    selected_top_k = st.slider(
        "top_k",
        min_value=1,
        max_value=10,
        value=CONFIG.top_k,
    )
    selected_chunk_size = st.slider(
        "chunk_size",
        min_value=40,
        max_value=500,
        value=CONFIG.chunk_size,
        step=10,
    )
    selected_overlap = st.slider(
        "overlap",
        min_value=0,
        max_value=max(1, selected_chunk_size - 1),
        value=min(CONFIG.overlap, max(0, selected_chunk_size - 1)),
        step=1,
    )

# Section d'entrée
st.markdown("### 📝 Saisie")
col1, col2 = st.columns([1, 2], gap="medium")

with col1:
    st.markdown("**📤 Fichier PDF**")
    uploaded_files = st.file_uploader(
        "Déposez un ou plusieurs PDF",
        type="pdf",
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

selected_document_names: list[str] = []
if uploaded_files:
    all_document_names = [f.name for f in uploaded_files]
    selected_document_names = st.multiselect(
        "Documents à interroger",
        options=all_document_names,
        default=all_document_names,
        help=("Tu peux cibler seulement certains PDF " "pour la question courante."),
    )

with col2:
    st.markdown("**🎯 Votre question**")
    question = st.text_input(
        "Votre question:",
        placeholder="Ex: Résumez ce document en 3 points clés",
        label_visibility="collapsed",
    )

st.divider()

# Traitement
if uploaded_files and question:
    filtered_files = [
        f
        for f in uploaded_files
        if not selected_document_names or f.name in selected_document_names
    ]

    if not filtered_files:
        st.warning("Sélectionne au moins un document à interroger.")
        st.stop()

    temp_paths: list[str] = []
    temp_doc_names: list[str] = []

    for file in filtered_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.read())
            temp_paths.append(tmp.name)
            temp_doc_names.append(file.name)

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
        with st.spinner("📖 Extraction + indexation + recherche + IA..."):
            result = answer_question_from_pdfs_ollama(
                pdf_paths=temp_paths,
                question=question,
                model_name=selected_model,
                document_names=temp_doc_names,
                chunk_size=selected_chunk_size,
                overlap=selected_overlap,
                top_k=selected_top_k,
                use_langchain_chroma=use_langchain_chroma,
            )

        answer = result.get("answer", "")
        retrieved = result.get("sources", [])
        stats = result.get("stats", {"chunks": 0, "retrieved": 0})

        # Mise à jour statut
        col_status[0].markdown("✅ **PDF**")
        col_status[1].markdown("✅ **Indexation**")
        col_status[2].markdown("✅ **Recherche**")
        col_status[3].markdown("✅ **IA**")

        if not retrieved and "vide" in answer.lower():
            st.error(f"❌ {answer}")
        else:

            st.divider()

            # Affichage résultats
            st.markdown("### 📖 Résultats")

            # Réponse principale
            st.markdown("**💬 Réponse :**")

            # Conteneur pour la réponse avec support LaTeX/mathématiques
            with st.container():
                st.markdown('<div class="answer-box">', unsafe_allow_html=True)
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
                        document_name = source.get(
                            "document",
                            "Document inconnu",
                        )
                        chunk_preview = source.get("chunk", "")[:100]
                        st.markdown(
                            f"**Source {idx + 1}**  \n"
                            f"Document: {document_name}  \n"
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
                st.metric("📄 Documents", stats.get("documents", 0))
            with stat_col2:
                st.metric("📑 Chunks indexés", stats.get("chunks", 0))
            with stat_col3:
                avg_score = (
                    sum(s.get("score", 0) for s in retrieved) / len(retrieved) if retrieved else 0
                )
                st.metric("⭐ Score moyen", f"{avg_score:.1%}")

            st.success("✅ Analyse terminée avec succès!")

    except Exception as e:
        st.error(f"❌ Erreur: {str(e)}")
    finally:
        for tmp_path in temp_paths:
            Path(tmp_path).unlink(missing_ok=True)
else:
    # Message quand rien n'est chargé
    if not uploaded_files and not question:
        st.info("👈 Commencez par télécharger un PDF et poser une question!")
