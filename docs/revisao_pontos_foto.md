# Revisão do projeto face à fotografia

Data: 30/11/2026. Repositório consultado: [marianasobrall/UnimNeuron-EvolvingNF](https://github.com/marianasobrall/UnimNeuron-EvolvingNF), revisão `9d55ed0479ad91b0cdfda0acae71247a3467a324`, publicada em 29/11/2026.

A fotografia permite ler os pontos 7–11 e parte do 6. O ponto 12 está cortado e os pontos anteriores não aparecem completos. Na divisão de tarefas do grupo, os pontos 8, 9 e 10 continuam em aberto. A revisão identifica o que já existe para cada um.

## Ponto 6: recurring concept drift

Implementado em `experiments/recurring_drift.py`, com AAA/ABB como controlos e ABA/ABABA como recorrência. O resumo publicado contém 40 execuções: quatro cenários, cinco seeds, limites 5/None, 3 000 observações por fase. Há comparação com um modelo reiniciado sobre os mesmos exemplos de cada regresso e medição de ativações das regras anteriores. A ordem prever–aprender está correta e o gerador já produz características em [0,1], sem normalização futura.

A interpretação deve distinguir sobrevivência, uso das regras e vantagem preditiva face ao reinício. Nenhuma destas medidas isoladas prova recuperação de conhecimento. O limiar de recuperação é relativo ao desempenho anterior do próprio modelo: atingir rapidamente um limiar baixo não significa ter F1 elevado.

## Ponto 7: comparar 5, 10, 20 e None

Antes desta alteração, a cobertura era parcial: o ponto 6 compara 5/None; a experiência de retenção inclui 5/10/20, mas não None e usa só uma seed para 10/20. As experiências diferem nos dados e não devem ser reunidas como uma única comparação controlada.

Acrescentado `experiments/rule_budget.py`, com a grelha completa de quatro orçamentos, os quatro cenários do ponto 6 e cinco seeds. Mantêm-se os dados, parâmetros, política original e avaliação prequential. O notebook `experiments/7_rule_budget.ipynb` explica o projeto, o protocolo, resultados e limites. O resumo e a verificação da execução ficam em `results/7_rule_budget/full/`.

## Ponto 8: comparar estratégias de retenção

Há uma experiência preliminar de suporte, LRU adaptada e FIFO em `src/eviction.py`, com testes, notebook e resultados em `results/6_retention/`. A comparação foi publicada num commit identificado como incompleto.

O desenho é desigual: três seeds para ABA com cinco regras; 10/20 apenas com seed 42. Na LRU, “uso” significa ganhar a maior ativação durante a previsão. FIFO/LRU protegem a candidata nova e escolhem a vítima entre residentes; a política de suporte permite rejeitar a própria candidata. É uma diferença do mecanismo de admissão, além da ordenação das vítimas, que deve acompanhar a interpretação. Não se alterou esta contribuição.

## Ponto 9: alterações da memória após drift

A análise anterior de memória, identificada como ponto 3 em `docs/point3_rule_memory.md`, fornece trabalho de base para o ponto 9. Os scripts `rule_memory.py` e `rule_activation_trace.py` comparam centros, sigma e suporte das mesmas regras e distinguem regras novas e removidas. No ensaio Agrawal, as comparações abrangem 1999→3000 e 1999→3500.

Esta análise é descritiva: um centro ter mudado ou uma regra ter sobrevivido não demonstra retenção ou esquecimento de um conceito. A experiência Agrawal herda normalização pelo stream completo. Parte dos CSV foi retirada do GitHub, mas o código permite regenerá-los.

## Ponto 10: desempenho preditivo

Os estudos de complexidade, recorrência e retenção já fornecem macro-F1 prequential por fase ou bloco. Os dois últimos também medem recuperação, enquanto os estudos Sine e Agrawal iniciais apresentam sobretudo accuracy. Estas medições são trabalho de base para a avaliação do ponto 10. No ponto 7, o F1 é apresentado para comparar os quatro orçamentos.

O F1 global deve ser distinguido da média dos F1 das janelas. No código de recuperação, “não atingido” deve continuar separado de zero observações. A recuperação relativamente a um limiar do próprio modelo é diferente de comparar todos os modelos num patamar preditivo comum.

## Ponto 11: gráficos de evolução

Há timelines e duração das regras, ativações, centros/sigma, F1 e gráficos de retenção em experiências distintas. Existem saídas publicadas em `results/1_baseline_sine/` a `results/6_retention/`. O novo ponto 7 produz curvas F1/regras e uma figura de criações/rejeições e desempenho/tamanho da base de regras.

Há uma lacuna concreta no ponto 5: `5_drift_types.ipynb` tem células executadas e figuras incorporadas, mas lê `results/7_drift_types/summary.json`, que não está na árvore publicada. A abertura do notebook permite ver os outputs; “Run All” num clone novo falha até regenerar os dados. Não foi executada nem corrigida essa experiência. O nome da pasta `7_drift_types` refere-se ao ponto 5, não à nova comparação de orçamentos.

## Ponto 12 e pontos anteriores

Não é possível confirmar o cumprimento de texto que não se consegue ler integralmente na fotografia. Há interpretação escrita nos notebooks e documentos; falta o requisito completo para julgar o ponto 12.

O restante código demonstra reprodução Sine, observação dos eventos, três níveis estacionários de complexidade e drift Agrawal. Estes artefactos foram consultados como contexto, sem lhes atribuir requisitos invisíveis na imagem.

## Qualidade e problemas transversais

Os 30 testes anteriores passaram na revisão atual; os dois novos testes do ponto 7 elevam o total para 32. Isto verifica os casos cobertos, não toda a validade científica de todas as conclusões. Os modelos originais foram preservados e a nova instrumentação é comparada com a referência.

Os scripts antigos usam min–max calculado sobre o stream completo. A previsão preceder a atualização não elimina a informação futura introduzida pelo pré-processamento. É aceitável documentar isto como reprodução do protocolo original; não é uma avaliação estritamente online. Os novos streams A/B já evitam esse passo.

O gráfico de complexidade sobrepõe a referência teórica de Bayes para **accuracy** a curvas de **macro-F1**. São métricas diferentes; essa linha não deve ser apresentada como um teto teórico do macro-F1. Não foi alterada.

Alguns resultados detalhados foram ignorados no Git. É possível reconstruí-los, mas os comandos e as dependências têm de ser executados antes de certos notebooks. O ponto 7 inclui tabelas agregadas e figuras para consulta imediata, além do script que regenera o detalhe.
