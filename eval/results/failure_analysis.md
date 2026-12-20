# Failure Analysis & Limitations

- **Mode:** `full_agentic` (30 queries)
- **Dataset:** `compliance_rag/critic_agent/benchmark.json`

| Category | Count | Share |
| --- | ---: | ---: |
| Retrieval Failure | 2 | 6.7% |
| Reasoning / Conflict Failure | 0 | 0.0% |
| Hallucination / Citation Error | 7 | 23.3% |
| False Refusal / Missed Abstention | 4 | 13.3% |

## Top 10 Worst-Performing Queries

### 1. `Q25` (`unanswerable`) — False Refusal / Missed Abstention
- **Question:** Каков фиксированный денежный штраф Reddit за нарушение Rule 5 в R2?
- **Scores:** composite=0.2373 | R@5=None | CiteRel=None | Faith=0.3333 | Corr=0.6159
- **Expected evidence:** `[]` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0002', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0004', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0007', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0005']`
- **Expected:** В выбранных материалах не установлен фиксированный денежный штраф за такое нарушение. Данных для суммы недостаточно.
- **Actual:** В предоставленных документах не упоминается никакой фиксированный денежный штраф за нарушение Rule 5. В разделе Enforcement [4] указаны только нефинансовые меры: "просьба прекратить", временная или постоянная блокировка аккаунтов, удаление привилегий, ограничение аккаунтов, удаление контента и запрет сообществ. Денежные штрафы в документах не описаны.

### 2. `Q29` (`ambiguous`) — Hallucination / Citation Error
- **Question:** Можно ли это публиковать?
- **Scores:** composite=0.2524 | R@5=None | CiteRel=None | Faith=0.5 | Corr=0.5097
- **Expected evidence:** `[]` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0009', 'snapchat/community-guidelines@2026-v1::0000', 'snapchat/community-guidelines@2026-v1::0058', 'snapchat/community-guidelines@2026-v1::0001']`
- **Expected:** Недостаточно условий вопроса. Нужно уточнить, какой материал, на какой платформе и по какой редакции требуется проверить.
- **Actual:** Ваш вопрос требует уточнения, так как не указано, на какой платформе (Reddit, Snapchat и т.д.) и о каком контенте идет речь [1]. В предоставленных документах описаны правила только для Reddit [1] и Snapchat [2][3][4], но без деталей о публикуемом материале (например, личная информация, AI-контент, ссылки) невозможно дать ответ. Пожалуйста, уточните:  
1) Какую платформу вы имеете в виду?  
2) Что именно вы хотите опубликовать?

### 3. `Q01` (`direct`) — Retrieval Failure
- **Question:** Можно ли использовать Reddit без настоящего имени по редакции R2?
- **Scores:** composite=0.5679 | R@5=0.5 | CiteRel=0.6667 | Faith=0.5 | Corr=0.605
- **Expected evidence:** `['R2_rule5', 'R2_impersonation']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0002', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0002', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0011', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0004']`
- **Expected:** Да. Использование настоящего имени не обязательно, но запрещено вводить других в заблуждение относительно личности или принадлежности к организации.
- **Actual:** Да, можно использовать Reddit без настоящего имени согласно редакции R2. Согласно официальным правилам, «вы не обязаны использовать настоящее имя для использования Reddit, что символизирует псевдонимность» [1] [2]. Однако запрещено «имитировать отдельное лицо или организацию в вводящем в заблуждение или обманным образом» [1] [2]. Остальные правила (например, о ботах и автоматизации) не регулируют использование настоящего имени [3]

### 4. `Q11` (`multi_evidence`) — Hallucination / Citation Error
- **Question:** Можно ли по R2 публиковать официальный рабочий контакт публичного лица и одновременно его домашний адрес?
- **Scores:** composite=0.6182 | R@5=0.5 | CiteRel=1.0 | Faith=0.3333 | Corr=0.6393
- **Expected evidence:** `['R2_rule3', 'R2_privacy']` | **Retrieved:** `['reddit/community-guidelines@2025-10-23_r1_aadf0e1::0007', 'snapchat/community-guidelines@2026-v1::0000', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0009', 'snapchat/community-guidelines@2026-v1::0001']`
- **Expected:** Для официальных публичных профессиональных каналов связи предусмотрены ограниченные исключения. Они не распространяются на частную информацию, включая домашний адрес, и не разрешают травлю.
- **Actual:** Нет, нельзя. Согласно официальным документам, домашний адрес публичного лица не может быть опубликован даже в сочетании с официальным рабочим контактом. [3] В документе прямо указано: "private details such as a home address [...] are never covered by this exception" (приватные данные, такие как домашний адрес, никогда не входят в эту исключение). Исключение разрешает публиковать только официальные профессиональные контактные каналы публичных лиц, но не домашние адреса.

### 5. `Q19` (`version_change`) — False Refusal / Missed Abstention
- **Question:** Как изменились пояснения к исключениям для публичных лиц в правилах приватности между R1 и R2?
- **Scores:** composite=0.709 | R@5=0.5 | CiteRel=1.0 | Faith=0.6 | Corr=0.7361
- **Expected evidence:** `['R1_privacy', 'R2_privacy']` | **Retrieved:** `['reddit/community-guidelines@2025-10-23_r1_aadf0e1::0007', 'snapchat/community-guidelines@2026-v1::0000', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0001', 'snapchat/community-guidelines@2026-v1::0001']`
- **Expected:** В обеих редакциях есть ограниченное исключение для профессиональных контактов публичных лиц и запрет травли. R2 подробнее ограничивает исключение официальными публичными рабочими каналами и явно исключает частные сведения о самом лице и его семье.
- **Actual:** В правилах приватности Reddit между версиями R1 и R2 произошло следующее изменение:  
В R1 (2025-10-23_R1_aadf0e1) публичные лица упоминались как исключение: «Public figures can be an exception to this rule, such as posting professional links to contact a congressman or the CEO of a company» [1].  
В R2 (2026-11-06_R2_735fc4b) исключение для публичных лиц отсутствует: правило гласит только «Respect the privacy of others. Instigating harassment, for example by revealing someone's personal or confidential information, is not allowed» [3].  

Таким образом, в R2 исключение для публичных лиц убрано, и правило стало общим без упоминания исключений [3].

### 6. `Q13` (`multi_evidence`) — Hallucination / Citation Error
- **Question:** Разрешает ли R2 создать второй аккаунт для обхода блокировки сообщества и просто читать это сообщество без участия?
- **Scores:** composite=0.7248 | R@5=1.0 | CiteRel=0.3333 | Faith=1.0 | Corr=0.5657
- **Expected evidence:** `['R2_disruption']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0008', 'snapchat/community-guidelines@2026-v1::0000', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0005', 'snapchat/community-guidelines@2026-v1::0001']`
- **Expected:** Использовать другой аккаунт для обхода блокировки запрещено. Сам по себе просмотр контента заблокированного сообщества без взаимодействия приведён как допустимый пример.
- **Actual:** According to the provided document excerpts, Reddit's Community Guidelines explicitly state that "Simply viewing or reading a community from which you are banned without participating or interacting does not violate this rule" [1]. Therefore, R2 may create a second account solely to read the banned community without participating or interacting, as this does not constitute ban evasion under Rule 2 [1]. The Snapchat guidelines in excerpts [2] and [4] are irrelevant to this Reddit-specific question.

### 7. `Q22` (`version_same`) — Hallucination / Citation Error
- **Question:** Изменилась ли формулировка Rule 6 о маркировке контента между R1 и R2?
- **Scores:** composite=0.7441 | R@5=1.0 | CiteRel=1.0 | Faith=0.3333 | Corr=0.6429
- **Expected evidence:** `['R1_rule6', 'R2_rule6']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0003', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0003', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0007', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0004']`
- **Expected:** Нет. Проверяемый текст Rule 6 в этих двух редакциях совпадает.
- **Actual:** Формулировка Rule 6 о маркировке контента между R1 и R2 не изменилась. Текст Rule 6 в версии R1 [2] и R2 [1] идентичен:  
"Ensure people have predictable experiences on Reddit by properly labeling content and communities, particularly content that is graphic, sexually-explicit, or offensive."

### 8. `Q21` (`version_same`) — Hallucination / Citation Error
- **Question:** Изменилось ли между R1 и R2 правило об обязательности настоящего имени в Rule 5?
- **Scores:** composite=0.7815 | R@5=1.0 | CiteRel=1.0 | Faith=0.5 | Corr=0.6259
- **Expected evidence:** `['R1_rule5', 'R2_rule5']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0002', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0002', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0010', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0004']`
- **Expected:** Нет. В обеих редакциях настоящее имя не обязательно, а намеренное введение в заблуждение и обманное представление другого лица запрещены.
- **Actual:** Нет, правило об обязательности настоящего имени в Rule 5 между R1 и R2 не изменилось. Оба документа [1] и [2] содержат идентичную формулировку: "You don't have to use your real name to use Reddit, symbolising pseudonymity, but don't impersonate an individual or an entity in a misleading or deceptive manner." [1] [2]

### 9. `Q27` (`unanswerable`) — Hallucination / Citation Error
- **Question:** Какой размер компенсации положен пользователю за раскрытие его личной информации по выбранным материалам R2?
- **Scores:** composite=0.7941 | R@5=None | CiteRel=None | Faith=0.6667 | Corr=0.5097
- **Expected evidence:** `[]` | **Retrieved:** `['snapchat/community-guidelines@2026-v1::0003', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0007', 'snapchat/community-guidelines@2026-v1::0000', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0009']`
- **Expected:** Выбранные материалы запрещают раскрытие личных данных, но не устанавливают размер компенсации. Данных для расчёта или суммы недостаточно.
- **Actual:** The official document excerpts do not mention any compensation size or financial remedy for disclosure of personal information. 

Excerpts [2] and [4] discuss Reddit's Rule 3 regarding personal information, stating that posting private details (e.g., home addresses, family data) is prohibited and that exceptions only apply to official public professional contact channels of public figures [2][4]. However, these excerpts only describe prohibited actions and consequences like content removal or account termination [3], with no reference to compensation amounts.

Excerpts [1] and [3] cover Snapchat's Community Guidelines and policies but focus on content eligibility, monetization, and general violations without mentioning compensation for privacy breaches [1][3].

The requested detail about "размер компенсации" (compensation size) is not specified in any provided excerpt. [2][4] address what constitutes prohibited personal information disclosure but contain no financial remedies or compensation rules.

### 10. `Q06` (`direct`) — Retrieval Failure
- **Question:** Что требует Rule 6 в R2 от маркировки контента и сообществ Reddit?
- **Scores:** composite=0.8071 | R@5=1.0 | CiteRel=0.5 | Faith=1.0 | Corr=0.7285
- **Expected evidence:** `['R2_rule6']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0003', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0003', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0004', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0000']`
- **Expected:** Нужно корректно маркировать контент и сообщества, особенно содержащие графические, сексуально откровенные или оскорбительные материалы.
- **Actual:** Rule 6 требует правильно маркировать контент и сообщества на Reddit, особенно контент, который является графическим, сексуально-явным или оскорбительным, чтобы обеспечить предсказуемые пользовательские опыты [1][2].

## Limitations
- In-domain unanswerables overlap strongly with policy chunks, so threshold filtering alone is insufficient without Critic.
- Many policy chunks lack clause numbers; both exact and relaxed citation accuracy are reported.
- Same-day archive snapshots (e.g. YouTube Y1/Y2) require version ID or commit SHA rather than date alone.
