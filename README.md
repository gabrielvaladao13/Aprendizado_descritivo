# Projeto de Aprendizado Descritivo

Repositorio de entrega do trabalho da disciplina de Aprendizado Descritivo.
O projeto analisa sequencias de futebol a partir de dados de rastreamento,
eventos e representacoes latentes, com foco na caracterizacao das jogadas e na
mineracao de padroes descritivos.

O material principal da etapa descritiva esta concentrado em:

- `characterization/`: pipeline de caracterizacao das sequencias e entidades.
- `pattern_mining.py`: funcoes de mineracao de padroes frequentes e Exceptional
  Model Mining (EMM).
- `season_split_experiment.ipynb`: notebook principal dos experimentos,
  incluindo separacao por temporada, analise de clusters e mineracao dos
  padroes descritivos.
- `Relatorio.pdf`: artigo/relatorio final entregue para a disciplina.

## Escopo do repositorio

Este repositorio contem o codigo e os notebooks relacionados a etapa de
aprendizado descritivo. A implementacao do modelo JEPA/FC-JEPA nao foi incluida,
pois o foco da entrega e a analise descritiva realizada sobre as representacoes
e caracterizacoes ja geradas.

Os dados usados no projeto tambem nao foram enviados ao GitHub. Eles sao
privados/restritos e nao podem ser redistribuidos publicamente. Por isso, os
arquivos brutos de tracking, eventos, stores latentes, bases intermediarias e
saidas grandes devem ser mantidos localmente por quem tiver autorizacao de
acesso.

## Objetivo

O objetivo da analise foi transformar sequencias de futebol em atributos
interpretaveis e, a partir deles, investigar padroes de comportamento em
agrupamentos de jogadores/jogadas. A etapa descritiva inclui:

- limpeza e alinhamento dos dados de tracking, eventos e metadados latentes;
- extracao de caracteristicas espaciais, temporais, contextuais e taticas;
- rotulacao baseada em regras para sequencias e entidades;
- analise por separacao de temporadas para reduzir vazamento temporal;
- mineracao de itemsets frequentes por cluster;
- comparacao de padroes excepcionais por lift, WRAcc e diferencas de modelo.

## Estrutura

```text
.
|-- README.md
|-- Relatorio.pdf
|-- pattern_mining.py
|-- season_split_experiment.ipynb
`-- characterization/
    |-- README.md
    |-- main.py
    |-- core.py
    |-- features.py
    |-- rules.py
    |-- tracking.py
    |-- tests.py
    `-- notebooks/
        |-- sequence_characterization.ipynb
        `-- explore_characterization_outputs.ipynb
```

## Caracterizacao

A pasta `characterization/` gera tabelas auditaveis de rotulos e features a
partir de sequencias presentes em stores latentes. Ela usa os identificadores da
store latente apenas para selecionar `match_id` e `sequence_id`, e calcula os
atributos descritivos diretamente dos dados de tracking e eventos do provedor.

Principais saidas esperadas:

- `sequence_labels.parquet`: uma linha por sequencia caracterizada.
- `entity_labels.parquet`: uma linha por entidade da sequencia, como jogador,
  bola, time atacante e time defensor.
- `label_assignments.parquet`: formato longo com os rotulos atribuidos.
- `manifest.json`: metadados, contagens e informacoes de proveniencia.

Mais detalhes estao documentados em `characterization/README.md`.

## Mineracao de padroes

O arquivo `pattern_mining.py` implementa as funcoes usadas para transformar
rotulos de caracterizacao em transacoes e minerar padroes:

- itemsets frequentes por cluster com FP-Growth;
- contraste dos itemsets dentro e fora do cluster;
- metricas como suporte, lift e WRAcc;
- EMM baseado em diferencas de correlacao entre variaveis numericas;
- estabilidade de padroes entre temporadas.

Essas funcoes sao chamadas pelo notebook `season_split_experiment.ipynb`.

## Reproducao

Como os dados e o codigo do JEPA/FC-JEPA nao estao no repositorio, a reproducao
completa exige acesso local aos dados privados e ao ambiente original que fornece
os modulos auxiliares `data.*` e `latents.*`.

Dependencias Python usadas na parte descritiva incluem, entre outras:

- `numpy`
- `pandas`
- `pyarrow`
- `torch`
- `tqdm`
- `scikit-learn`
- `matplotlib`
- `mlxtend`
- `jupyter`

Exemplo de execucao da caracterizacao, assumindo que os dados privados estejam
organizados localmente:

```powershell
python -m characterization.main `
  --store_dir _data/latent/latent_v1 `
  --lmdb_root _data/processed `
  --tracking_root _data/tracking/premier_league/2024-2025 `
  --event_root _data/events/premier_league/24-25 `
  --out_dir _data/characterization_all `
  --verbose
```

Depois da caracterizacao, o notebook `season_split_experiment.ipynb` executa a
analise experimental e a mineracao de padroes. Os notebooks em
`characterization/notebooks/` ajudam a rodar e inspecionar a etapa de
caracterizacao.

## Observacoes

- Pacotes de software e ambientes virtuais nao devem ser versionados.
- Dados privados, pesos, stores latentes e saidas derivadas grandes devem ficar
  fora do Git.
- O PDF do relatorio esta incluido como documento final da entrega escrita.
