# Football Recruitment Analytics Workbench

Explorar jogadores, comparar perfis, encontrar alternativas estatisticamente semelhantes e medir até que ponto
os números são fiáveis. Python, SQL e Streamlit sobre os dados abertos da StatsBomb (EURO 2024, 51 jogos).

*Projeto de portfólio: não foi usado por nenhum clube.*

![Comparação de jogadores](docs/screenshots/comparison.png)

## O que faz

- **Perfis**: progressão, criação, finalização, posse e defesa por 90, com percentis dentro da posição.
- **Incerteza**: 1000 reamostragens de jogos, intervalos de 90% e 95%, distribuição do ranking e ajuste
  (shrinkage) para amostras pequenas.
- **Semelhança**: jogadores mais próximos dentro da mesma família posicional, com os indicadores que o explicam.
- **Perfis de função**: K-Means e misturas gaussianas, com teste de estabilidade e veredito.
- **Expected threat**: grelha própria 16x12, mapas no relvado, contributo de passes e conduções.
- **Relatórios**: nota de um jogador em Markdown, exportação CSV e consultas SQL em `sql/`.

## Instalar e executar

```bash
python -m venv .venv && source .venv/bin/activate      # fish: source .venv/bin/activate.fish
pip install -r requirements.txt
python -m xt.download
python -m xt.report
streamlit run app/streamlit_app.py
```

Testes: `pytest`.

## O que diz a validação

- O xT somado por equipa acompanha o xG de bola corrida em jogos fora do ajuste (r = 0,68, associação no
  mesmo jogo).
- Como medida do perigo de cada zona, a grelha é **fraca**: r = 0,12 fora da amostra, contra 0,09 usando só a
  coordenada x.
- Não há capacidade preditiva demonstrada (16 equipas, r = 0,25).
- Os perfis de função são quase todos instáveis com um só torneio.

Detalhe (em inglês): [metodologia](docs/METHODOLOGY.md) · [case study](docs/RECRUITMENT-CASE-STUDY.md) ·
[modelo de dados](docs/DATA_MODEL.md).

## Limitações

Um torneio curto, 3 a 7 jogos por jogador, adversários desiguais. Só dados de eventos: sem tracking, dados
físicos, idade, contratos ou valor de mercado. Guarda-redes sem perfil.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/statsbomb/logo-reversed.png">
  <img alt="Hudl StatsBomb" src="assets/statsbomb/logo-default.png" width="240">
</picture>

Dados fornecidos pela [StatsBomb](https://github.com/statsbomb/open-data).
