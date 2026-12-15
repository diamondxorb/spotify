# 🎧 Hybrid Music RecSys — Recomendação Musical Multi-Fonte

## 📌 Visão Geral & Motivação

Plataformas de streaming utilizam algoritmos proprietários que frequentemente priorizam retenção comercial em vez da curadoria pessoal do ouvinte. Este projeto propõe um **Sistema de Recomendação Musical Híbrido** construído do zero a partir do histórico e da curadoria pessoal do usuário — unificando **arquivos MP3 locais**, **playlists exportadas via Exportify (CSV)** e **histórico de reproduções (scrobbles / ListenBrainz)**.

O objetivo é descobrir novas músicas alinhadas ao gosto do usuário combinando **análise acústica direta do áudio (MIR — Music Information Retrieval)**, **enriquecimento semântico de tags** e **Filtragem Colaborativa baseada em vizinhança**, mantendo transparência, explicabilidade e utilizando apenas **APIs 100% gratuitas**.


## 🏗️ Arquitetura do Sistema

```mermaid
flowchart LR
    A["Fontes Pessoais<br/>MP3s • Exportify • Scrobbles • ListenBrainz"] --> B["Ingestão & Dedup<br/>Mutagen + RapidFuzz"]
    B --> C["Enriquecimento<br/>Librosa 30s • Deezer • MusicBrainz"]
    C --> D[("Dataset Master<br/>Parquet")]
    D --> E["Perfilamento & Ranking<br/>Vibes + Candidatas + MMR"]
    E --> F["App Streamlit<br/>Classic Mac HIG 1992"]
```


## 🖥️ Interface Interativa (Classic Macintosh System 7 / HIG 1992)

O frontend em Streamlit (`app.py`) foi estilizado seguindo o *Macintosh Human Interface Guidelines (1992)* e o *Classic Macintosh UI Kit*, oferecendo:

- **Minha Biblioteca:** filtros por fonte/gênero/busca, cartão central com capa do álbum, player de preview de 30s, **gráfico de radar acústico** vs. média da biblioteca, botão de **análise acústica sob demanda** e **Top 5 músicas mais parecidas**.
- **Comparar Músicas:** comparação lado a lado (**Faixa A vs. Faixa B**) com radar sobreposto, tags em comum e score de similaridade híbrida.
- **Exportify:** visualização das playlists CSV importadas com galeria de capas cruzada com `playcount`, BPM e tags.
- **Map (Países):** mapa mundi estático inspirado no *Map Control Panel v7.0* mostrando de quais países vêm os artistas mais ouvidos da biblioteca.
- **Visão Geral & Mapa Sonoro:** *scatter plot* interativo `BPM × Energia`, Top Artistas, Top Tags, Décadas e sobreposição entre fontes.


## ⚙️ Como Funciona

### 1. Ingestão Multi-Fonte & Perfilamento (Content-Based)
- **Biblioteca Unificada:** combina MP3s locais (`mutagen`), playlists CSV do Exportify (PT/EN), CSV de scrobbles e histórico do ListenBrainz em um schema único com deduplicação fuzzy (`rapidfuzz`) e preservação de `playcount`.
- **Áudio Bruto (MIR):** extração de 32 descritores acústicos via `librosa` em 22.050 Hz (mono), recortando o **trecho central de 30s** dos MP3s locais para comparabilidade direta com os *previews* de 30s da Deezer — andamento (BPM), energia (RMS), centroide espectral (brilho), *Zero-Crossing Rate*, 13 MFCCs (timbre) e 12 bins de Chroma (harmonia).
- **Semântica & Origem:** coleta de Top-5 tags de gênero/mood e país de origem dos artistas via API aberta do MusicBrainz (com fallback de gênero local / TheAudioDB), com cache incremental em JSON.
- **Clusterização de "Vibes":** agrupa as faixas do usuário (K-Means / HDBSCAN) para representar diferentes perfis de gosto em vez de uma única média global.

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
├── assets/
│   └── icons/                   # Ícones SVG 8-bit (Classic Macintosh UI Kit)
├── .streamlit/
│   └── config.toml              # Tema claro base compatível com System 7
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
│   ├── external_apis.py         # Integração Deezer, ListenBrainz, MusicBrainz e TheAudioDB
│   ├── pipeline.py              # Orquestrador incremental e persistência master (.parquet)
│   ├── recommender.py           # Ranking híbrido e re-ranking de diversidade
│   └── metrics.py               # Precision@K, Recall@K, NDCG@K, ILD
├── tests/                       # Testes automatizados (pytest)
├── app.py                       # Interface interativa em Streamlit (Classic Macintosh)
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
- **APIs Externas (100% gratuitas):** ListenBrainz API (histórico e artistas similares), MusicBrainz API (tags semânticas e país de origem), Deezer API (*previews* 30s, capas, duração e relacionados), TheAudioDB (fallback)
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

3. **Execute o pipeline incremental da Camada 1:**
   ```bash
   # Sincroniza fontes, enriquece tags e extrai áudio apenas para faixas inéditas
   python -m src.pipeline --max-audio 200 --max-artists 100

   # (Opcional) Enriquece país de origem dos artistas para a aba Map
   python -m src.external_apis --enrich-countries --max-artists 150
   ```

4. **Inicie a interface interativa e/ou execute os testes:**
   ```bash
   streamlit run app.py
   pytest -v
   ```


## 🗺️ Roadmap

O planejamento detalhado de entregas está documentado em [`BACKLOG.md`](./BACKLOG.md).

- [x] **Epic 1:** Ingestão Multi-Fonte & Extração de Áudio
- [ ] **Epic 2:** EDA, Vetorização & Clusterização de Vibes
- [ ] **Epic 3:** Motor de Descoberta (*Candidate Generation*)
- [ ] **Epic 4:** Ranking Híbrido & Avaliação Offline
- [ ] **Epic 5:** App Streamlit & Explicabilidade *(explorador, comparador e mapa já disponíveis!)*
