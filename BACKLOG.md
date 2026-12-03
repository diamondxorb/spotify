# 📋 Backlog do Projeto — Hybrid Music RecSys

Este documento organiza o desenvolvimento do projeto em **Epics** e **Issues**, prontos para serem migrados para o GitHub Issues / Projects.

## Epic 1: Ingestão Local & Extração de Áudio (Camada 1)
> **Objetivo:** Transformar a pasta local de arquivos MP3 em um dataset estruturado, enriquecido e persistido com cache.

- [ ] **Issue 1.1 — Scanner de MP3 e Leitura de Metadados** `[Prioridade: Alta]`
  - **Descrição:** Criar script com `mutagen` para percorrer recursivamente a pasta de MP3s e extrair `title`, `artist`, `album`, `year`, `genre` e `duration`.
  - **Critério de Aceite:** Lidar com arquivos sem tags ID3 (usando fallback pelo nome do arquivo) e gerar um DataFrame limpo sem interromper a execução em arquivos corrompidos.

- [ ] **Issue 1.2 — Pipeline de Extração Acústica (`librosa`)** `[Prioridade: Alta]`
  - **Descrição:** Implementar função que recebe um arquivo de áudio e extrai BPM, RMS (energia), centroide espectral, *Zero-Crossing Rate*, média/desvio dos MFCCs e Chroma.
  - **Critério de Aceite:** Processar um lote de teste de 10 músicas em tempo razoável (padronizando taxa de amostragem e recortando trecho central de 30s para consistência com os *previews* da Deezer).

- [ ] **Issue 1.3 — Enriquecimento Semântico via Last.fm** `[Prioridade: Média]`
  - **Descrição:** Integrar endpoints `track.getTopTags` e `artist.getTopTags` do Last.fm com tratamento de *rate limit*.
  - **Critério de Aceite:** Retornar as Top-5 tags relevantes por faixa, usando a tag de gênero local do MP3 apenas como *fallback*.

- [ ] **Issue 1.4 — Persistência e Cache Incremental** `[Prioridade: Média]`
  - **Descrição:** Salvar o dataset processado em `.parquet` (ou SQLite) usando hash do arquivo como identificador único.
  - **Critério de Aceite:** Ao adicionar novas músicas na pasta e rodar o script novamente, apenas os arquivos novos são processados.


## Epic 2: Perfilamento do Gosto & EDA
> **Objetivo:** Entender a estrutura da biblioteca pessoal e modelar os diferentes perfis ("vibes") do usuário.

- [ ] **Issue 2.1 — Análise Exploratória (EDA)** `[Prioridade: Média]`
  - **Descrição:** Criar notebook `01_eda_library.ipynb` explorando distribuição de BPM, energia, artistas mais recorrentes, décadas e nuvem de tags.
  - **Critério de Aceite:** Gráficos salvos e documentados com insights reais sobre o gosto musical da biblioteca.

- [ ] **Issue 2.2 — Engenharia de Features e Vetorização** `[Prioridade: Alta]`
  - **Descrição:** Normalizar features acústicas (`StandardScaler`) e vetorizar tags do Last.fm (TF-IDF), combinando ambos em um vetor de representação por música.
  - **Critério de Aceite:** Pipeline reprodutível (`scikit-learn` `Pipeline`/`ColumnTransformer`) salvo para transformar novas músicas candidatas na mesma escala.

- [ ] **Issue 2.3 — Clusterização de "Vibes"** `[Prioridade: Alta]`
  - **Descrição:** Aplicar K-Means e HDBSCAN (com redução de dimensionalidade via UMAP/PCA para visualização) para identificar subgrupos de preferência.
  - **Critério de Aceite:** Clusters interpretáveis (avaliados por *Silhouette Score* e inspeção manual das faixas centrais de cada grupo).


## Epic 3: Motor de Descoberta — Candidate Generation (Camada 2)
> **Objetivo:** Coletar músicas fora da biblioteca local que tenham potencial de recomendação.

- [ ] **Issue 3.1 — Coleta de Candidatas via Filtragem Colaborativa** `[Prioridade: Alta]`
  - **Descrição:** Consultar `track.getSimilar` e `artist.getSimilar` no Last.fm a partir das faixas/artistas da biblioteca para montar um pool de candidatas com score colaborativo.
  - **Critério de Aceite:** Pool estruturado com pelo menos 300–500 faixas candidatas únicas salvas em cache.

- [ ] **Issue 3.2 — Deduplicação e Filtro de Biblioteca** `[Prioridade: Média]`
  - **Descrição:** Remover candidatas que já existem no iPod utilizando *fuzzy matching* (`rapidfuzz`) em `artista + título`.
  - **Critério de Aceite:** Nenhuma música já presente na biblioteca local (mesmo com variações como "Remastered" ou "feat.") aparece no pool final.

- [ ] **Issue 3.3 — Extração Acústica das Candidatas (Deezer API)** `[Prioridade: Alta]`
  - **Descrição:** Buscar o *preview* MP3 de 30s de cada candidata na API pública da Deezer e aplicar exatamente o mesmo extrator da Issue 1.2.
  - **Critério de Aceite:** Candidatas com vetor acústico compatível com o dataset local; tratamento limpo para faixas sem *preview* disponível.


## Epic 4: Ranking Híbrido & Avaliação Offline (Camada 3)
> **Objetivo:** Combinar os sinais de recomendação e validar a eficácia com métricas de RecSys.

- [ ] **Issue 4.1 — Implementação do Scorer Híbrido** `[Prioridade: Alta]`
  - **Descrição:** Calcular similaridade de cosseno entre cada candidata e os centróides dos clusters do usuário, combinando com o score colaborativo via peso ajustável $\alpha$.
  - **Critério de Aceite:** Função `recommend(cluster_id=None, top_k=10, alpha=0.5)` retornando lista ordenada com decomposição dos scores.

- [ ] **Issue 4.2 — Re-ranking de Diversidade** `[Prioridade: Média]`
  - **Descrição:** Aplicar penalização (ex: MMR — *Maximal Marginal Relevance* ou limite por artista) para evitar recomendações repetitivas.
  - **Critério de Aceite:** Aumento mensurável da *Intra-List Diversity (ILD)* sem queda brusca na relevância.

- [ ] **Issue 4.3 — Validação Offline (Benchmark)** `[Prioridade: Alta]`
  - **Descrição:** Criar notebook `02_offline_eval.ipynb` ocultando 20% das músicas da biblioteca local e medindo `Precision@K`, `Recall@K`, `NDCG@K` e `ILD`.
  - **Critério de Aceite:** Tabela comparativa concluída (Content-Based vs. Colaborativo vs. Híbrido) e resultados adicionados ao `README.md`.


## Epic 5: Interface & Acabamento de Portfólio
> **Objetivo:** Entregar uma ferramenta útil no dia a dia e visualmente atrativa.

- [ ] **Issue 5.1 — App Interativo em Streamlit** `[Prioridade: Média]`
  - **Descrição:** Criar interface onde o usuário escolhe uma "vibe" (cluster) ou música semente, ajusta o peso $\alpha$, ouve o *preview* de 30s direto no app e vê um gráfico de radar comparando a música recomendada com seu perfil.
  - **Critério de Aceite:** App rodando localmente sem erros, com player funcional e explicação visual clara de cada recomendação.