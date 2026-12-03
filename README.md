# 🎧 Hybrid Music RecSys — Recomendação Musical Multi-Fonte (MP3, Exportify & Scrobbles)

## 📌 Visão Geral & Motivação

Plataformas de streaming utilizam algoritmos proprietários que frequentemente priorizam retenção comercial em vez da curadoria pessoal do ouvinte. Este projeto propõe um **Sistema de Recomendação Musical Híbrido** construído do zero a partir do histórico e da curadoria pessoal do usuário — unificando **arquivos MP3 locais**, **playlists exportadas via Exportify (CSV)** e **histórico de reproduções (scrobbles / ListenBrainz)**.

O objetivo é descobrir novas músicas alinhadas ao gosto do usuário combinando **análise acústica direta do áudio (MIR — Music Information Retrieval)**, **enriquecimento semântico de tags** e **Filtragem Colaborativa baseada em vizinhança**, mantendo transparência e explicabilidade em cada recomendação e utilizando apenas **APIs 100% gratuitas**.


## 🏗️ Arquitetura do Sistema

```mermaid
flowchart TD
    subgraph L1["Camada 1 — Ingestão Multi-Fonte & Perfilamento"]
        A1["Pasta Local de MP3s"] --> B1["Scanner de Metadados (Mutagen)"]
        A2["Playlists Exportify (CSV)"] --> U["Unificação & Deduplicação (RapidFuzz)"]
        A3["Histórico de Scrobbles / ListenBrainz"] --> U
        B1 --> U

        A1 --> C["Extração Acústica 30s Centrais (Librosa)"]
        U -->|"Faixas sem MP3 local"| C2["Preview 30s (Deezer API)"]
        C2 --> C
        U --> D["Enriquecimento Semântico (MusicBrainz API)"]

        C --> E[("Dataset Unificado (Parquet)")]
        D --> E
        U --> E
        E --> F["Vetorização & Clusterização de Vibes"]
    end

    subgraph L2["Camada 2 — Geração de Candidatas"]
        E --> G["Candidate Generation (ListenBrainz & Deezer)"]
        G --> H["Filtro & Deduplicação vs Biblioteca (RapidFuzz)"]
        H --> I["Download de Previews 30s & Capas (Deezer API)"]
        I --> J["Extração Acústica das Candidatas (Librosa)"]
    end

    subgraph L3["Camada 3 — Ranking Híbrido & Interface"]
        F --> K["Motor de Ranking Híbrido"]
        J --> K
        K --> L["Re-ranking de Diversidade (MMR)"]
        L --> M["App Interativo & Explicabilidade (Streamlit)"]
    end
```


## ⚙️ Como Funciona

### 1. Ingestão Multi-Fonte & Perfilamento (Content-Based)
- **Biblioteca Unificada:** Combina MP3s locais (`mutagen`), playlists CSV do Exportify (PT/EN), CSV de scrobbles e histórico do ListenBrainz em um schema único com deduplicação fuzzy (`rapidfuzz`) e preservação de `playcount`.
- **Áudio Bruto (MIR):** Extração de 32 descritores acústicos via `librosa` em 22.050 Hz (mono), recortando o **trecho central de 30s** dos MP3s locais para comparabilidade direta com os *previews* de 30s da Deezer — incluindo andamento (BPM), energia (RMS), centroide espectral (brilho), *Zero-Crossing Rate*, 13 MFCCs (timbre) e 12 bins de Chroma (harmonia).
- **Semântica:** Coleta de tags de gênero e atmosfera (*mood*) via API aberta do MusicBrainz (com fallback de gênero local / TheAudioDB), vetorizadas com TF-IDF.
- **Clusterização de "Vibes":** Como preferências musicais são multifacetadas, as faixas do usuário são agrupadas (K-Means / HDBSCAN) para representar diferentes perfis de gosto em vez de uma única média global.

### 2. Geração de Candidatas (Collaborative Filtering)
- Utiliza o grafo de similaridade colaborativa do ListenBrainz e artistas relacionados da Deezer (`/artist/{id}/related` + `/top`) para coletar faixas fora da biblioteca unificada.
- Remove duplicatas e variações de escrita via *fuzzy matching* (`rapidfuzz`).
- Baixa *previews* de 30 segundos (e capas de álbum) via API pública da Deezer para extrair exatamente o mesmo vetor acústico das músicas candidatas.

### 3. Ranking Híbrido & Diversidade
Cada música candidata $i$ recebe uma pontuação final que balanceia o sinal colaborativo e a aderência acústica/semântica ao cluster mais próximo do usuário:

$$\text{Score}(i) = \alpha \cdot S_{\text{colaborativo}}(i) + (1 - \alpha) \cdot S_{\text{conteúdo}}(i)$$

Onde $\alpha \in [0, 1]$ controla o peso entre descoberta social e fidelidade sonora. Em seguida, uma etapa de *re-ranking* penaliza repetições excessivas de um mesmo artista para preservar a diversidade da lista.


## 📊 Avaliação Offline (Benchmark)

A validação é conduzida via *hold-out* (ocultando 20% da biblioteca unificada como conjunto de teste) para comparar o desempenho das abordagens individuais contra o modelo híbrido:

| Modelo | Precision@10 | Recall@10 | NDCG@10 | Intra-List Diversity (ILD) |
| :--- | :---: | :---: | :---: | :---: |
| Content-Based (Áudio + Tags) | *Em breve* | *Em breve* | *Em breve* | *Em breve* |
| Collaborative Filtering (ListenBrainz/Deezer) | *Em breve* | *Em breve* | *Em breve* | *Em breve* |
| **Híbrido (Proposto)** | *Em breve* | *Em breve* | *Em breve* | *Em breve* |


## 📂 Estrutura do Repositório

```text
hybrid-music-recsys/
├── data/
│   ├── raw/
│   │   ├── exportify/           # CSVs exportados de playlists (Exportify)
│   │   └── scrobbles/           # CSV de histórico de scrobbles
│   └── processed/               # Datasets processados e vetorizados (.parquet)
├── notebooks/
│   ├── 01_eda_library.ipynb     # Análise exploratória e clusterização de vibes
│   └── 02_offline_eval.ipynb    # Benchmark: Content vs CF vs Híbrido
├── src/
│   ├── ingestion.py             # Scanner MP3, Exportify, Scrobbles, ListenBrainz e deduplicação
│   ├── audio_features.py        # Pipeline de extração acústica (librosa + fallback Deezer)
│   ├── external_apis.py         # Integração Deezer, ListenBrainz e MusicBrainz
│   ├── recommender.py           # Ranking híbrido e re-ranking de diversidade
│   └── metrics.py               # Precision@K, Recall@K, NDCG@K, ILD
├── tests/                       # Testes automatizados (pytest)
├── app.py                       # Interface interativa em Streamlit
├── BACKLOG.md                   # Epics, Issues e critérios de aceite
├── .env.example                 # Modelo de variáveis de ambiente
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 🛠️ Stack Tecnológica

- **Linguagem:** Python 3.10+
- **Áudio & Metadados:** `librosa`, `mutagen`, `soundfile`
- **Ciência de Dados & ML:** `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `hdbscan`, `rapidfuzz`
- **APIs Externas (100% gratuitas):** ListenBrainz API (histórico de escuta e artistas similares), MusicBrainz API (tags semânticas), Deezer API (*previews* de áudio, artistas relacionados e capas)
- **Visualização & App:** `streamlit`, `plotly`
- **Qualidade & Testes:** `pytest`


## 🚀 Como Executar Localmente

1. **Clone o repositório, crie o ambiente virtual e instale as dependências:**
   ```bash
   git clone https://github.com/seu-usuario/hybrid-music-recsys.git
   cd hybrid-music-recsys
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure as variáveis de ambiente e fontes locais:**
   - Copie `.env.example` para `.env` e preencha `MP3_LIBRARY_PATH` (e opcionalmente `LISTENBRAINZ_USERNAME`).
   - Coloque seus CSVs do Exportify em `data/raw/exportify/` e seu CSV de scrobbles (se tiver) em `data/raw/scrobbles/`.

3. **Execute o pipeline de ingestão e extração acústica:**
   ```bash
   # Extrai metadados e features acústicas dos MP3s locais (salva cache em Parquet)
   python -m src.audio_features

   # Unifica MP3s, Exportify, Scrobbles e ListenBrainz com deduplicação fuzzy
   python -m src.ingestion --unify --min-scrobbles 3
   ```

4. **Execute os testes automatizados:**
   ```bash
   pytest -v
   ```


## 🗺️ Roadmap

O planejamento detalhado de entregas está documentado em [`BACKLOG.md`](./BACKLOG.md).

- [ ] **Epic 1:** Ingestão Multi-Fonte & Extração de Áudio
- [ ] **Epic 2:** EDA, Vetorização & Clusterização de Vibes
- [ ] **Epic 3:** Motor de Descoberta (*Candidate Generation*)
- [ ] **Epic 4:** Ranking Híbrido & Avaliação Offline
- [ ] **Epic 5:** App Streamlit & Explicabilidade
