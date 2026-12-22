# Failure Analysis & Limitations

- **Mode:** `full_agentic` (10 queries)
- **Dataset:** `compliance_rag/critic_agent/benchmark.json`

| Category | Count | Share |
| --- | ---: | ---: |
| Retrieval Failure | 0 | 0.0% |
| Reasoning / Conflict Failure | 0 | 0.0% |
| Hallucination / Citation Error | 1 | 10.0% |
| False Refusal / Missed Abstention | 7 | 70.0% |

## Top 10 Worst-Performing Queries

### 1. `Q09` (`multi_evidence`) — False Refusal / Missed Abstention
- **Question:** Разрешены ли по R2 псевдоним и фан-аккаунт знаменитости, и где проходит граница допустимого?
- **Scores:** composite=0.4108 | R@5=1.0 | CiteRel=0.0 | Faith=0.5 | Corr=0.1431
- **Expected evidence:** `['R2_rule5', 'R2_impersonation']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0010', 'sber/35_zadach@2026-v1::0045', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0002', 'sber/35_zadach@2026-v1::0114', 'sber/35_zadach@2026-v1::0112']`
- **Expected:** Псевдоним допустим. Фан-аккаунт допустим, если не присваивает личность знаменитости при общении. Обманное представление личности или связи с организацией запрещено; для фанатских и пародийных аккаунтов рекомендуется ясно обозначать назначение.
- **Actual:** В найденных фрагментах не нашёл сведений, которые отвечают на вопрос. Уточните, что именно нужно проверить, или выберите документ по этой теме.

### 2. `Q10` (`multi_evidence`) — False Refusal / Missed Abstention
- **Question:** Как по R2 различаются спам и манипуляция голосами?
- **Scores:** composite=0.4259 | R@5=1.0 | CiteRel=0.0 | Faith=0.5 | Corr=0.2036
- **Expected evidence:** `['R2_spam', 'R2_disruption']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0007', 'snapchat/community-guidelines@2026-v1::0003', 'snapchat/community-guidelines@2026-v1::0056', 'snapchat/community-guidelines@2026-v1::0001', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0008', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0000', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0000']`
- **Expected:** Спам — повторяющиеся или нежелательные действия с негативным влиянием, в том числе массовые публикации. Манипуляция голосами включает искусственное изменение голосования через несколько аккаунтов, сервисы, автоматизацию или координацию группы. Оба поведения запрещены.
- **Actual:** В найденных фрагментах не нашёл сведений, которые отвечают на вопрос. Уточните, что именно нужно проверить, или выберите документ по этой теме.

### 3. `Q08` (`direct`) — False Refusal / Missed Abstention
- **Question:** Можно ли по R2 создавать аккаунты Reddit автоматизированными или агентными средствами?
- **Scores:** composite=0.4427 | R@5=1.0 | CiteRel=0.0 | Faith=0.5 | Corr=0.2709
- **Expected evidence:** `['R2_site']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0011', 'snapchat/community-guidelines@2026-v1::0003', 'snapchat/community-guidelines@2026-v1::0017', 'snapchat/community-guidelines@2026-v1::0058', 'sber/35_zadach@2026-v1::0008', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0002', 'sber/35_zadach@2026-v1::0105']`
- **Expected:** Такое создание аккаунтов прямо включено в примеры нарушений разъяснения Rule 8.
- **Actual:** В найденных фрагментах не нашёл сведений, которые отвечают на вопрос. Уточните, что именно нужно проверить, или выберите документ по этой теме.

### 4. `Q06` (`direct`) — False Refusal / Missed Abstention
- **Question:** Что требует Rule 6 в R2 от маркировки контента и сообществ Reddit?
- **Scores:** composite=0.4431 | R@5=1.0 | CiteRel=0.0 | Faith=0.5 | Corr=0.2724
- **Expected evidence:** `['R2_rule6']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0003', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0003', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0000', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0000']`
- **Expected:** Нужно корректно маркировать контент и сообщества, особенно содержащие графические, сексуально откровенные или оскорбительные материалы.
- **Actual:** В найденных фрагментах не нашёл сведений, которые отвечают на вопрос. Уточните, что именно нужно проверить, или выберите документ по этой теме.

### 5. `Q05` (`direct`) — False Refusal / Missed Abstention
- **Question:** Разрешает ли R2 публиковать личные данные человека только потому, что они уже доступны на другом сайте?
- **Scores:** composite=0.4474 | R@5=1.0 | CiteRel=0.0 | Faith=0.5 | Corr=0.2896
- **Expected evidence:** `['R2_privacy']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0009', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0007', 'snapchat/community-guidelines@2026-v1::0004', 'snapchat/community-guidelines@2026-v1::0003', 'sber/35_zadach@2026-v1::0112', 'sber/35_zadach@2026-v1::0060']`
- **Expected:** Нет автоматического разрешения. Доступность в другом месте не делает публикацию допустимой, если она создаёт риск для безопасности человека.
- **Actual:** В найденных фрагментах не нашёл сведений, которые отвечают на вопрос. Уточните, что именно нужно проверить, или выберите документ по этой теме.

### 6. `Q04` (`direct`) — False Refusal / Missed Abstention
- **Question:** Разрешает ли R2 только просматривать сообщество Reddit после блокировки в нём, без участия?
- **Scores:** composite=0.4576 | R@5=1.0 | CiteRel=0.0 | Faith=0.5 | Corr=0.3305
- **Expected evidence:** `['R2_disruption']` | **Retrieved:** `['reddit/community-guidelines@2025-10-23_r1_aadf0e1::0004', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0011', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0008', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0004', 'sber/35_zadach@2026-v1::0072', 'sber/35_zadach@2026-v1::0141']`
- **Expected:** Да. Просмотр без взаимодействия приведён как пример поведения, не нарушающего это правило.
- **Actual:** В найденных фрагментах не нашёл сведений, которые отвечают на вопрос. Уточните, что именно нужно проверить, или выберите документ по этой теме.

### 7. `Q03` (`direct`) — False Refusal / Missed Abstention
- **Question:** К кому обратиться, если непонятно, считается ли публикация спамом в конкретном сообществе Reddit по R2?
- **Scores:** composite=0.4842 | R@5=1.0 | CiteRel=0.0 | Faith=0.5 | Corr=0.4366
- **Expected evidence:** `['R2_spam']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0011', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0007', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0009', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0004', 'sber/35_zadach@2026-v1::0046', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0000', 'sber/35_zadach@2026-v1::0013']`
- **Expected:** Проверить дополнительные правила сообщества и обратиться за разъяснением к его модераторам.
- **Actual:** В найденных фрагментах не нашёл сведений, которые отвечают на вопрос. Уточните, что именно нужно проверить, или выберите документ по этой теме.

### 8. `Q02` (`direct`) — Hallucination / Citation Error
- **Question:** Считается ли спамом только автоматическая массовая активность по редакции R2?
- **Scores:** composite=0.6537 | R@5=1.0 | CiteRel=1.0 | Faith=0.0 | Corr=0.615
- **Expected evidence:** `['R2_spam']` | **Retrieved:** `['snapchat/community-guidelines@2026-v1::0056', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0007', 'snapchat/community-guidelines@2026-v1::0008', 'snapchat/community-guidelines@2026-v1::0004', 'sber/35_zadach@2026-v1::0047', 'sber/35_zadach@2026-v1::0046', 'sber/35_zadach@2026-v1::0141']`
- **Expected:** Нет. Определение охватывает как автоматические, так и ручные повторяющиеся или нежелательные действия, которые негативно влияют на пользователей, сообщества или Reddit.
- **Actual:** Нет, спам в R2 не ограничен только автоматической массовой активностью. [2]  
Согласно документу, спам определён как «повторяющиеся, нежелательные и/или незапрошенные действия, как автоматизированные, так и ручные». [2]

### 9. `Q01` (`direct`) — Low Score
- **Question:** Можно ли использовать Reddit без настоящего имени по редакции R2?
- **Scores:** composite=0.7511 | R@5=0.5 | CiteRel=1.0 | Faith=1.0 | Corr=0.5044
- **Expected evidence:** `['R2_rule5', 'R2_impersonation']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0011', 'reddit/community-guidelines@2026-11-06_r2_735fc4b::0002', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0002', 'snapchat/community-guidelines@2026-v1::0003']`
- **Expected:** Да. Использование настоящего имени не обязательно, но запрещено вводить других в заблуждение относительно личности или принадлежности к организации.
- **Actual:** Да, можно использовать Reddit без настоящего имени по редакции R2. [2]

### 10. `Q07` (`direct`) — Low Score
- **Question:** Какие меры к аккаунтам перечислены в Enforcement редакции R2?
- **Scores:** composite=0.9139 | R@5=1.0 | CiteRel=1.0 | Faith=1.0 | Corr=0.6554
- **Expected evidence:** `['R2_enforcement']` | **Retrieved:** `['reddit/community-guidelines@2026-11-06_r2_735fc4b::0005', 'reddit/community-guidelines@2025-10-23_r1_aadf0e1::0005', 'snapchat/community-guidelines@2026-v1::0002', 'snapchat/community-guidelines@2026-v1::0053']`
- **Expected:** Временная или постоянная приостановка аккаунта, снятие привилегий либо добавление ограничений. Перечень мер в документе открытый.
- **Actual:** В Enforcement разделе R2 перечислены следующие меры к аккаунтам:

- Временная или постоянная блокировка аккаунтов [1]
- Удаление привилегий или добавление ограничений к аккаунтам [1]

## Limitations
- In-domain unanswerables overlap strongly with policy chunks, so threshold filtering alone is insufficient without Critic.
- Many policy chunks lack clause numbers; both exact and relaxed citation accuracy are reported.
- Same-day archive snapshots (e.g. YouTube Y1/Y2) require version ID or commit SHA rather than date alone.
