# Ponto 7: resultados e reprodução

Execução de 30/11/2026. Modelo UnimNeuron-Safe, política original de menor suporte, cenários AAA/ABB/ABA/ABABA, cinco seeds (0–4), limites 5/10/20/None, 3 000 observações por fase. São 80 execuções e 840 000 observações avaliadas.

| Cenário | Limite | Macro-F1 médio ± DP | Regras finais (média) | Criações (média) | Remoções imediatas (média) |
|---|---:|---:|---:|---:|---:|
| AAA | 5 | 0.5805 ± 0.0506 | 5.0 | 7741.0 | 7724.2 |
| AAA | 10 | 0.6802 ± 0.0234 | 10.0 | 4168.4 | 3793.6 |
| AAA | 20 | 0.7268 ± 0.0481 | 20.0 | 1947.6 | 1748.0 |
| AAA | none | 0.7336 ± 0.0729 | 65.2 | 65.2 | 0.0 |
| ABB | 5 | 0.5537 ± 0.0308 | 5.0 | 5856.2 | 5839.4 |
| ABB | 10 | 0.6633 ± 0.0534 | 10.0 | 3825.0 | 3593.2 |
| ABB | 20 | 0.6790 ± 0.0647 | 20.0 | 2026.6 | 1912.8 |
| ABB | none | 0.7703 ± 0.0302 | 84.8 | 84.8 | 0.0 |
| ABA | 5 | 0.5742 ± 0.0325 | 5.0 | 6749.8 | 6733.0 |
| ABA | 10 | 0.6718 ± 0.0212 | 10.0 | 4380.6 | 4119.2 |
| ABA | 20 | 0.6981 ± 0.0393 | 20.0 | 2369.2 | 2281.8 |
| ABA | none | 0.7728 ± 0.0322 | 82.4 | 82.4 | 0.0 |
| ABABA | 5 | 0.5796 ± 0.0297 | 5.0 | 11484.8 | 11468.0 |
| ABABA | 10 | 0.6668 ± 0.0209 | 10.0 | 7611.4 | 7215.4 |
| ABABA | 20 | 0.7000 ± 0.0321 | 20.0 | 4064.6 | 3926.0 |
| ABABA | none | 0.7881 ± 0.0210 | 95.0 | 95.0 | 0.0 |

O desvio padrão é amostral entre cinco seeds. As diferenças emparelhadas estão em `summary.json`, no campo `paired_differences`. Não são testes de significância.

Em AAA, a maior média observada é sem limite, com macro-F1 0.7336.
Em ABB, a maior média observada é sem limite, com macro-F1 0.7703.
Em ABA, a maior média observada é sem limite, com macro-F1 0.7728.
Em ABABA, a maior média observada é sem limite, com macro-F1 0.7881.

O efeito não tem de ser monotónico em todas as seeds. A política original pode rejeitar candidatas no instante da criação; uma contagem ativa constante não significa ausência de atividade estrutural. O estudo mede o efeito do orçamento nestes streams, sem estabelecer uma conclusão universal sobre desempenho, memória ou custo em RAM.

Validação: 32 testes passaram (30 anteriores e dois novos). O verificador independente recalculou F1 e eventos das 80 execuções, confirmou o orçamento em cada observação e confirmou os resultados globais e contagens finais das 40 condições já publicadas no ponto 6.

## Consultar e repetir

Abrir `experiments/7_rule_budget.ipynb`. O notebook está executado e contém as tabelas e figuras. Explica o pipeline anterior, as diferenças entre métricas, o desenho do ponto 7 e a leitura dos resultados. A revisão das outras partes está em `docs/revisao_pontos_foto.md`.

Para instalar apenas o necessário ao ponto 7 e ao notebook num ambiente Python:

```bash
python -m pip install numpy matplotlib pandas
python -m pip install -r requirements-notebooks.txt
```

As versões efetivamente executadas estão no manifesto `summary.json`. O gerador do ponto 7 não depende do River nem dos outros classificadores usados nas experiências antigas.

Para repetir a experiência, na raiz do repositório ou da pasta extraída:

```bash
python experiments/rule_budget.py --workers 4 --output results/7_rule_budget/nova_execucao
python -m unittest discover -s tests -v
```

A nova execução exige uma pasta que ainda não exista. Para a consultar no notebook, alterar `OUT` na primeira célula. Por defeito só são criados JSON e figuras, sem CSV. O notebook constrói as tabelas a partir do JSON. Os registos desta execução foram auditados e compactados num único ficheiro local, excluído do Git e deste pacote. Para uma nova auditoria independente, usar a opção --details e depois executar python experiments/verify_rule_budget.py --output CAMINHO_DA_NOVA_EXECUCAO.

Os scripts, modelos e módulos anteriores incluídos no pacote são dependências e contexto copiados da revisão de base. Os seus resultados completos não fazem parte desta entrega compacta. O pacote contém os resultados completos da comparação de orçamentos do ponto 7.

Implementação, revisão e documentação preparadas com assistência do OpenAI Codex em 30/11/2026. O grupo deve rever e compreender as decisões antes da entrega.
