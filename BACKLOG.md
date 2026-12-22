# 📋 Backlog do Projeto — Hybrid Music RecSys

Este documento organiza o desenvolvimento do projeto em **Epics** e **Issues**, prontos para serem migrados para o GitHub Issues / Projects.

## Epic 1: Ingestão Multi-Fonte & Extração de Áudio (Camada 1)

> **Objetivo:** Unificar a biblioteca pessoal a partir de múltiplas fontes (MP3s locais, CSV do Exportify e histórico do ListenBrainz) em um dataset estruturado, enriquecido e persistido com cache.

* [x] **Issue 1.1 — Scanner de MP3 e Leitura de Metadados** `[Prioridade: Alta]`
  * **Descrição:** Criar script com `mutagen` para percorrer recursivamente a pasta de MP3s e extrair `title`, `artist`, `album`, `year`, `genre` e `duration`.
  * **Critério de Aceite:** Lidar com arquivos sem tags ID3 (usando fallback pelo nome do arquivo) e gerar um DataFrame limpo sem interromper a execução em arquivos corrompidos.

* [x] **Issue 1.2 — Conectores de Fontes Externas (Exportify CSV & ListenBrainz)** `[Prioridade: Alta]`
  * **Descrição:** Criar módulos de ingestão para importar playlists/curtidas via CSV do Exportify e histórico de reprodução (*listens* / *top recordings*) via API gratuita do ListenBrainz.
  * **Critério de Aceite:** Padronizar todas as fontes (MP3, Exportify, ListenBrainz) em um schema unificado (`track_id`, `artist`, `title`, `album`, `source`, `playcount`), aplicando deduplicação com `rapidfuzz` para evitar faixas repetidas entre fontes.

* [x] **Issue 1.3 — Pipeline de Extração Acústica (`librosa` + Fallback Deezer)** `[Prioridade: Alta]`
  * **Descrição:** Implementar extrator acústico (BPM, RMS, centroide espectral, *Zero-Crossing Rate*, MFCCs e Chroma) que lê diretamente o arquivo MP3 quando disponível localmente e busca o *preview* de 30s na API da Deezer para faixas vindas apenas do Exportify ou ListenBrainz.
  * **Critério de Aceite:** Padronizar a taxa de amostragem e recortar um trecho central de 30s dos MP3s locais para garantir comparabilidade direta com os *previews* da Deezer.

* [x] **Issue 1.4 — Enriquecimento Semântico via MusicBrainz** `[Prioridade: Média]`
  * **Descrição:** Integrar a API aberta do MusicBrainz (`recording` e `artist` com `inc=tags+genres`) com respeito ao *rate limit* (1 req/s) e `User-Agent` apropriado.
  * **Critério de Aceite:** Retornar as Top-5 tags relevantes por faixa, usando a tag de gênero local do MP3, metadados do Exportify ou TheAudioDB como *fallback*.

* [x] **Issue 1.5 — Persistência e Cache Incremental** `[Prioridade: Média]`
  * **Descrição:** Salvar o dataset processado em `.parquet` (ou SQLite) usando um identificador único por faixa/hash do arquivo.
  * **Critério de Aceite:** Ao adicionar novos MP3s, importar um novo CSV ou atualizar o ListenBrainz, apenas as faixas inéditas são processadas.

## Epic 2: Perfilamento do Gosto & EDA

> **Objetivo:** Entender a estrutura da biblioteca unificada e modelar os diferentes perfis ("vibes") do usuário.

* [x] **Issue 2.1 — Análise Exploratória (EDA)** `[Prioridade: Média]`
  * **Descrição:** Criar notebook `01_eda_library.ipynb` explorando distribuição de BPM, energia, artistas mais recorrentes, décadas, nuvem de tags e a sobreposição entre as fontes (MP3 vs. Exportify vs. ListenBrainz).
  * **Critério de Aceite:** Gráficos salvos e documentados com insights reais sobre o gosto musical da biblioteca.

* [x] **Issue 2.2 — Engenharia de Features e Vetorização** `[Prioridade: Alta]`
  * **Descrição:** Normalizar features acústicas (`StandardScaler`) e vetorizar tags semânticas do MusicBrainz (TF-IDF), combinando ambos em um vetor de representação por música (opcionalmente ponderando por `playcount` ou curadoria manual do MP3).
  * **Critério de Aceite:** Pipeline reprodutível (`scikit-learn` `Pipeline`/`ColumnTransformer`) salvo para transformar novas músicas candidatas na mesma escala.

* [x] **Issue 2.3 — Clusterização de "Vibes"** `[Prioridade: Alta]`
  * **Descrição:** Aplicar K-Means e HDBSCAN (com redução de dimensionalidade via UMAP/PCA para visualização) para identificar subgrupos de preferência.
  * **Critério de Aceite:** Clusters interpretáveis (avaliados por *Silhouette Score* e inspeção manual das faixas centrais de cada grupo).

## Epic 3: Motor de Descoberta — Candidate Generation (Camada 2)

> **Objetivo:** Coletar músicas fora da biblioteca unificada que tenham potencial de recomendação.

* [ ] **Issue 3.1 — Coleta de Candidatas via Filtragem Colaborativa (ListenBrainz & Deezer)** `[Prioridade: Alta]`
  * **Descrição:** Consultar artistas similares no ListenBrainz Labs API e artistas relacionados + top faixas na Deezer (`/artist/{id}/related` e `/artist/{id}/top`) a partir da biblioteca para montar um pool de candidatas com score colaborativo, preview e capa.
  * **Critério de Aceite:** Pool estruturado com pelo menos 300–500 faixas candidatas únicas salvas em cache.

* [ ] **Issue 3.2 — Deduplicação e Filtro de Biblioteca** `[Prioridade: Média]`
  * **Descrição:** Remover candidatas que já existem na biblioteca unificada utilizando *fuzzy matching* (`rapidfuzz`) em `artista + título`.
  * **Critério de Aceite:** Nenhuma música já presente nas fontes do usuário (mesmo com variações como "Remastered" ou "feat.") aparece no pool final.

* [ ] **Issue 3.3 — Extração Acústica das Candidatas (Deezer API)** `[Prioridade: Alta]`
  * **Descrição:** Buscar o *preview* MP3 de 30s de cada candidata na API pública da Deezer e aplicar exatamente o mesmo extrator da Issue 1.3.
  * **Critério de Aceite:** Candidatas com vetor acústico compatível com o dataset do usuário; tratamento limpo para faixas sem *preview* disponível.

## Epic 4: Ranking Híbrido & Avaliação Offline (Camada 3)

> **Objetivo:** Combinar os sinais de recomendação e validar a eficácia com métricas de RecSys.

* [ ] **Issue 4.1 — Implementação do Scorer Híbrido** `[Prioridade: Alta]`
  * **Descrição:** Calcular similaridade de cosseno entre cada candidata e os centróides dos clusters do usuário, combinando com o score colaborativo via peso ajustável $\alpha$.
  * **Critério de Aceite:** Função `recommend(cluster_id=None, top_k=10, alpha=0.5)` retornando lista ordenada com decomposição dos scores.

* [ ] **Issue 4.2 — Re-ranking de Diversidade** `[Prioridade: Média]`
  * **Descrição:** Aplicar penalização (ex: MMR — *Maximal Marginal Relevance* ou limite por artista) para evitar recomendações repetitivas.
  * **Critério de Aceite:** Aumento mensurável da *Intra-List Diversity (ILD)* sem queda brusca na relevância.

* [ ] **Issue 4.3 — Validação Offline (Benchmark)** `[Prioridade: Alta]`
  * **Descrição:** Criar notebook `02_offline_eval.ipynb` ocultando 20% das músicas da biblioteca unificada e medindo `Precision@K`, `Recall@K`, `NDCG@K` e `ILD`.
  * **Critério de Aceite:** Tabela comparativa concluída (Content-Based vs. Colaborativo vs. Híbrido) e resultados adicionados ao `README.md`.

## Epic 5: Interface & Acabamento de Portfólio

> **Objetivo:** Entregar uma ferramenta útil no dia a dia e visualmente atrativa.

* [ ] **Issue 5.1 — App Interativo em Streamlit** `[Prioridade: Média]`
  * **Descrição:** Criar interface onde o usuário escolhe uma "vibe" (cluster) ou música semente, ajusta o peso $\alpha$, ouve o *preview* de 30s direto no app e vê um gráfico de radar comparando a música recomendada com seu perfil.
  * **Critério de Aceite:** App rodando localmente sem erros, com player funcional e explicação visual clara de cada recomendação.