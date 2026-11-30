# 🍄 Regras de Associação com CHARM: base Mushroom

**Mineração de Dados, UNITINS. Grupo 5:** Daniel, Vladmir, Nedson, Paulo Henrique

Pipeline completo de regras de associação: EDA → pré-processamento → **CHARM** (itemsets fechados frequentes,
implementado do zero) → regras (suporte, confiança, lift, leverage, conviction) → aplicação web Streamlit com
**recomendador** e **dashboard**, empacotada em Docker.

## Estrutura
| Arquivo | Função |
|---|---|
| `charm.py` | Algoritmo CHARM + geração e poda de regras (comentado) |
| `item_mapping.py` | Traduz os itens 1–119 do FIMI para `atributo = valor` |
| `train.py` | EDA, pré-processamento, mineração e exportação (`artifacts/`) |
| `app.py` | Aplicação Streamlit (recomendador, dashboard, EDA, sobre) |
| `make_report.py` | Gera o relatório técnico em PDF |
| `data/` | `mushroom.dat` (FIMI) e `agaricus-lepiota.data/.names` (UCI) |

## Executar localmente
```bash
pip install -r requirements.txt
python train.py --min-support 0.20 --min-confidence 0.90
streamlit run app.py
```

## Docker
```bash
docker build -t charm-mushroom .
docker run -p 8501:8501 charm-mushroom      # http://localhost:8501
# publicar
docker tag charm-mushroom <usuario>/charm-mushroom:latest
docker push <usuario>/charm-mushroom:latest
```
Aplicação em nuvem: https://charm-mushroom.onrender.com  
Docker Hub: https://hub.docker.com/r/vladimircoutinho/charm-mushroom

No Render: *New → Web Service → Existing image* → `docker.io/<usuario>/charm-mushroom:latest`.
A porta é lida da variável `PORT`.

## Resultados (suporte ≥ 20%, confiança ≥ 90%, lift > 1)
- 8124 transações, 119 itens → 94 após pré-processamento
- 22.695 itemsets frequentes vs **1.184 fechados** (CHARM)
- 20.966 regras → **6.841 não redundantes**
- Ex.: `odor = fétido → classe = venenoso` (sup 26,6%, conf 100%, lift 2,07)
