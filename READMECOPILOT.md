# PDF RAG Chatbot

## Nom du projet
`rag-student-assistant`

---

## 🎯 Objectif du projet

Ce projet permet de créer un **assistant intelligent basé sur RAG (Retrieval-Augmented Generation)** capable de :

- Lire un ou plusieurs PDF déposés par l’utilisateur  
- Transformer le contenu en vecteurs (embeddings)  
- Stocker ces vecteurs dans une base vectorielle pour recherche rapide  
- Répondre à des questions posées sur le contenu du PDF  
- Fournir des **citations/pages sources** pour rendre les réponses fiables  


---

## 📚 Concepts clés utilisés

| Concept | Description | Pourquoi c’est important |
|---------|------------|-------------------------|
| **LLM (Large Language Model)** | Modèle génératif de texte | Génère des réponses compréhensibles et fluides |
| **Embeddings** | Représentation vectorielle du texte | Permet la recherche sémantique |
| **Vector Database (FAISS / Chroma)** | Base pour stocker et rechercher des vecteurs | Recherche rapide des passages pertinents |
| **Chunking** | Découpage des documents en morceaux | Améliore la qualité de recherche et du LLM |
| **Retrieval-Augmented Generation (RAG)** | Combinaison retrieval + génération | Permet au LLM de répondre à partir de tes propres documents |

---

## ⚙️ Pipeline du projet

1. **Upload PDF**  
2. **Parsing du PDF → texte**  
3. **Chunking → morceaux (~500 tokens)**  
4. **Embeddings → vecteurs**  
5. **Stockage dans une base vectorielle (FAISS/Chroma)**  
6. **L’utilisateur pose une question**  
7. **Récupération des chunks pertinents (retrieval)**  
8. **LLM génère la réponse en utilisant les chunks**  
9. **Affichage réponse + sources à l’utilisateur**

---

## 🛠️ Stack technique

- **Langage :** Python 3.10+  
- **Framework :** Streamlit pour l’interface web  
- **LLM :** OpenAI API (ou modèle HuggingFace local)  
- **Embeddings :** `all-MiniLM-L6-v2` via HuggingFace  
- **Vector DB :** FAISS (simple et rapide)  
- **Librairies clés :** LangChain, PyPDF, Streamlit  

---

## 🚀 Fonctionnalités

- **Upload PDF :** l’utilisateur peut glisser-déposer un ou plusieurs fichiers  
- **Interface interactive :** champ de question pour poser des questions sur le PDF  
- **Réponse contextuelle :** le LLM utilise uniquement les passages pertinents  
- **Citations / sources :** le chatbot indique la page ou l’extrait utilisé  
- **Multi-PDF support :** possibilité d’interroger plusieurs documents  

---

## 🏗️ Étapes de développement

### 1. Préparer l’environnement

- Installer Python 3.10+  
- Installer les librairies :  
```bash
pip install langchain chromadb faiss-cpu pypdf sentence-transformers openai streamlit
```
### 2. Upload et parsing des PDF

- Lire le PDF pour extraire le texte
- Vérifier que le texte est propre (éviter les caractères spéciaux ou les formules mal converties)

### 3. Chunking

- Découper le texte en morceaux (~500 tokens) avec overlap (~50 tokens)
- Tester plusieurs tailles pour voir l’impact sur la qualité des réponses

### 4. Génération des embeddings

- Transformer chaque chunk en vecteur via `all-MiniLM-L6-v2`
- Les vecteurs permettent de retrouver des passages similaires sémantiquement

### 5. Stockage dans une base vectorielle

- Créer une base FAISS ou Chroma pour stocker les vecteurs
- Permet un retrieval rapide avec la question de l’utilisateur

### 6. Retrieval

- Transformer la question en vecteur
- Récupérer les k chunks les plus proches (par défaut k=3-5)

### 7. Génération avec LLM

- Fournir les chunks pertinents au LLM dans le prompt
- Demander explicitement au modèle de ne pas halluciner et de citer les sources

### 8. Interface Streamlit

- Upload PDF
- Champ pour poser une question
- Affichage de la réponse + sources
- Optionnel : boutons pour tester différents paramètres (k, chunk size, embeddings)
