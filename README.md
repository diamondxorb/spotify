# 🎧 Hybrid Music RecSys — Recomendação Musical a partir de Biblioteca Local (MP3)

## 📌 Visão Geral & Motivação

Plataformas de streaming utilizam algoritmos proprietários que frequentemente priorizam retenção comercial em vez da curadoria pessoal do ouvinte. Este projeto propõe um **Sistema de Recomendação Musical Híbrido** construído do zero a partir de uma biblioteca pessoal de arquivos MP3 (curadoria manual de um player offline).

O objetivo é descobrir novas músicas alinhadas ao gosto do usuário combinando **análise acústica direta do áudio (MIR — Music Information Retrieval)**, **enriquecimento semântico de tags** e **Filtragem Colaborativa baseada em vizinhança**, mantendo transparência e explicabilidade em cada recomendação.


## 🏗️ Arquitetura do Sistema

```mermaid
flowchart TD
    A[Pasta Local de MP3s] --> B[Extração de Metadados - Mutagen]
    A --> C[Extração Acústica - Librosa]
    B --> D[Enriquecimento de Tags - MusicBrainz API]
    C --> E[(Dataset Local - Parquet/SQLite)]
    D --> E

    E --> F[Vetorização & Clusterização de Vibes]
    B --> G[Candidate Generation - ListenBrainz & Deezer]
    G --> H[Filtro & Deduplicação - RapidFuzz]
    H --> I[Download de Previews 30s - Deezer API]
    I --> J[Extração Acústica das Candidatas]

    F --> K[Motor de Ranking Híbrido]
    J --> K
    K --> L[Re-ranking de Diversidade]
    L --> M[App Interativo & Explicabilidade - Streamlit]
```


## ⚙️ Como Funciona

### 1. Ingestão Local & Perfilamento (Content-Based)
- **Áudio Bruto:** Extração de descritores acústicos via `librosa`, incluindo andamento (BPM), energia (RMS), centroide espectral (brilho), *Zero-Crossing Rate*, MFCCs (timbre) e Chroma (harmonia).
- **Semântica:** Coleta de tags de gênero e atmosfera (*mood*) via API aberta do MusicBrainz (com fallback de gênero local / TheAudioDB), vetorizadas com TF-IDF.
- **Clusterização de "Vibes":** Como preferências musicais são multifacetadas, as faixas locais são agrupadas (K-Means / HDBSCAN) para representar diferentes perfis de gosto em vez de uma única média global.

### 2. Geração de Candidatas (Collaborative Filtering)
- Utiliza o grafo de similaridade colaborativa do ListenBrainz e artistas relacionados da Deezer (`/artist/{id}/related` + `/top`) para coletar faixas fora da biblioteca local.
- Remove duplicatas e variações de escrita via *fuzzy matching* (`rapidfuzz`).
- Baixa *previews* de 30 segundos (e capas de álbum) via API pública da Deezer para extrair o mesmo vetor acústico das músicas candidatas.

### 3. Ranking Híbrido & Diversidade
Cada música candidata $i$ recebe uma pontuação final que balanceia o sinal colaborativo e a aderência acústica/semântica ao cluster mais próximo do usuário:

$$\text{Score}(i) = \alpha \cdot S_{\text{colaborativo}}(i) + (1 - \alpha) \cdot S_{\text{conteúdo}}(i)$$

Onde $\alpha \in [0, 1]$ controla o peso entre descoberta social e fidelidade sonora. Em seguida, uma etapa de *re-ranking* penaliza repetições excessivas de um mesmo artista para preservar a diversidade da lista.


## 📊 Avaliação Offline (Benchmark)

A validação é conduzida via *hold-out* (ocultando 20% da biblioteca local como conjunto de teste) para comparar o desempenho das abordagens individuais contra o modelo híbrido:

| Modelo | Precision@10 | Recall@10 | NDCG@10 | Intra-List Diversity (ILD) |
| :--- | :---: | :---: | :---: | :---: |
| Content-Based (Áudio + Tags) | *Em breve* | *Em breve* | *Em breve* | *Em breve* |
| Collaborative Filtering (ListenBrainz/Deezer) | *Em breve* | *Em breve* | *Em breve* | *Em breve* |
| **Híbrido (Proposto)** | *Em breve* | *Em breve* | *Em breve* | *Em breve* |


## 📂 Estrutura do Repositório

```text
hybrid-music-recsys/
├── data/
│   ├── raw/                     # Metadados brutos e caches de API
│   └── processed/               # Datasets vetorizados (.parquet)
├── notebooks/
│   ├── 01_eda_library.ipynb     # Análise exploratória e clusterização de vibes
│   └── 02_offline_eval.ipynb    # Benchmark: Content vs CF vs Híbrido
├── src/
│   ├── ingestion.py             # Scanner MP3 (mutagen) e cache
│   ├── audio_features.py        # Pipeline de extração acústica (librosa)
│   ├── external_apis.py         # Integração Deezer, ListenBrainz e MusicBrainz
│   ├── recommender.py           # Ranking híbrido e re-ranking de diversidade
│   └── metrics.py               # Precision@K, Recall@K, NDCG@K, ILD
├── app.py                       # Interface interativa em Streamlit
├── BACKLOG.md                   # Epics, Issues e critérios de aceite
├── requirements.txt
└── README.md
```

## 🛠️ Stack Tecnológica

- **Linguagem:** Python 3.10+
- **Áudio & Metadados:** `librosa`, `mutagen`, `soundfile`
- **Ciência de Dados & ML:** `pandas`, `numpy`, `scikit-learn`, `hdbscan`, `rapidfuzz`
- **APIs Externas (100% gratuitas):** ListenBrainz API (histórico de escuta e artistas similares), MusicBrainz API (tags semânticas), Deezer API (*previews* de áudio, artistas relacionados e capas)
- **Visualização & App:** `streamlit`, `plotly`


## 🚀 Como Executar Localmente

1. **Clone o repositório e instale as dependências:**
   ```bash
   git clone https://github.com/seu-usuario/hybrid-music-recsys.git
   cd hybrid-music-recsys
   pip install -r requirements.txt
   ```

2. **Configure as variáveis de ambiente:**
   Crie um arquivo `.env` na raiz do projeto (veja `.env.example`):
   ```env
   MP3_LIBRARY_PATH=/caminho/para/sua/pasta/de/mp3
   LISTENBRAINZ_USERNAME=seu_usuario_opcional
   ```

3. **Execute o pipeline de ingestão e inicie o app:**
   ```bash
   python -m src.ingestion
   streamlit run app.py
   ```


## 🗺️ Roadmap

O planejamento detalhado de entregas está documentado em [`BACKLOG.md`](./BACKLOG.md).

- [ ] **Epic 1:** Ingestão Local & Extração Acústica
- [ ] **Epic 2:** EDA, Vetorização & Clusterização de Vibes
- [ ] **Epic 3:** Motor de Descoberta (*Candidate Generation*)
- [ ] **Epic 4:** Ranking Híbrido & Avaliação Offline
- [ ] **Epic 5:** App Streamlit & Explicabilidade