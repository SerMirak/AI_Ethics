# Modération Éthique de Tweets par LLM Léger & Explicabilité (XAI)

Projet complet réalisé dans un notebook Jupyter exécuté de bout en bout : **`moderation_llm_xai.ipynb`**.

## Architecture du Projet

- `moderation_llm_xai.ipynb` : Notebook principal structuré selon les 5 parties recommandées :
  1. **Setup & chargement des données** (`data/labeled_data.csv`, nettoyage minimal, split stratifié Train / Val / Test).
  2. **Audit des biais & choix éthique (slides 27–28)** : analyse du déséquilibre des classes, du consensus annotateur, du biais lexical argot/AAVE vs discours haineux, et justification de la stratégie **`unbiased` (prédiction équitable)** face à l'approche `realistic`.
  3. **Benchmark de 3 méthodes d'adaptation sur `Qwen/Qwen2.5-0.5B-Instruct`** :
     - **Prompting** (Zero-Shot vs Few-Shot avec charte éthique),
     - **RAG** (`BAAI/bge-small-en-v1.5` récupérant règles de modération + exemples annotés à fort consensus),
     - **Fine-Tuning LoRA** (`PEFT`, 0,44 % de paramètres entraînables avec rééquilibrage et loss pondérée *unbiased*).
  4. **Application concrète à la modération** : calibration des seuils sur validation, gestion des cas limites (`BLOCK_HATE`, `HUMAN_REVIEW`, `WARN_OFFENSIVE`, `ALLOW`) et analyse des erreurs.
  5. **Explicabilité visuelle (XAI)** : comparaisons côte à côte **SHAP** et **LIME** sur 4 cas représentatifs (vrais positifs, erreur de classification, cas sensible argotique/AAVE) et discussion critique sur la fiabilité éthique.
- `data/labeled_data.csv` : Jeu de données Kaggle *Hate Speech and Offensive Language* (Davidson et al., 24 783 tweets).
- `figures/` : Visualisations haute résolution exportées automatiquement lors de l'exécution du notebook.
- `artifacts/lora_qwen25_unbiased/` : Poids de l'adaptateur LoRA du meilleur modèle retenu.

## Exécution

```bash
source .venv/bin/activate
jupyter lab moderation_llm_xai.ipynb
```
