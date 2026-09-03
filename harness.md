## 1. Ключевые тезисы

- **Управляющая оболочка (harness)** — это детерминированный слой выполнения вокруг языковой модели, который превращает модель в надёжного агента: цикл «цель — план — действие», инструменты, память, безопасность и наблюдаемость [S3], [S4], [S7].
- В 2026 году именно оболочка, а не модель, стала главным источником дифференциации: смена оболочки на одной и той же модели может изменить результат с 23% до 52% (pass@1) [S28].
- Правильная оболочка строится вокруг принципов: декларативные спецификации, принудительные ограничения, песочница, бюджеты, слоистая защита, глубокая наблюдаемость и постоянное превращение исправлений в переиспользуемые правила [S2], [S5], [S7], [S21].
- Оболочка — это не разовая разработка, а платформа: она должна переживать смену моделей и фреймворков, поэтому критически важны модульность и версионирование интерфейсов [S6].

## 2. Что подтверждено источниками

### 2.1. Определение и компоненты

Управляющая оболочка — это инфраструктура, которая оборачивает ИИ-модель для управления длительными задачами. Она не является самим агентом; это программная система, которая управляет тем, как агент работает, обеспечивая его надёжность, эффективность и управляемость [S3].

Минимальный набор компонентов включает:
- **цикл «цель — план — действие»**;
- **доступ к инструментам** (терминал, файловая система, API);
- **управление контекстом и памятью**;
- **координацию нескольких агентов**;
- **границы разрешений и безопасности** [S4].

Более полная модель выделяет шесть компонентов: безопасность и управление, состояние и постоянство, оркестрация и инструменты, память, наблюдаемость, оценки [S30].

### 2.2. Ключевые практики построения

**Принудительная функция.** Рекомендуется начинать с правила «никакого ручного кода» для нового модуля или рефакторинга — это заставляет инвестировать в оболочку с самого начала. Пример: OpenAI построила и выпустила внутренний продукт с объёмом кода более 1 миллиона строк, не написав вручную ни одной строки, используя агентов Codex под строгим ограничением «no manual code». Это привело к созданию robust-оболочки и многократному росту скорости разработки [S2].

**Декларативное определение намерений.** Вместо низкоуровневых инструкций следует использовать спецификации высокого уровня, архитектурные решения (ADR) и схемы. Это позволяет централизованно enforcing границы и давать агентам локальную автономию [S2].

**Трассируемость.** Необходимо логировать каждый шаг агента и анализировать кластеры ошибок. Это основной инструмент отладки при неожиданных решениях агента [S2], [S6].

**Постоянные исправления.** Разовые исправления должны превращаться в переиспользуемые ограничения: новые правила линтера, субагенты или схемы валидации. Это предотвращает повторение ошибок [S2].

**Слоистая защита.** Используются комбинации входной валидации, фильтрации вывода, оценки рисков инструментов и триггеров вмешательства человека [S1]. Рекомендуется минимум три уровня риска для действий агента и паттерн «черновик — коммит» для опасных операций [S7].

**Песочница.** Агенту нужна изолированная среда, где он может выполнять работу без риска повредить другие системы [S5]. Это также позволяет безопасно тестировать и воспроизводить сценарии [S24].

**Управление контекстом.** Не следует сваливать всю историю диалога в каждый ход. Контекст должен собираться послойно, а недоверенные данные (например, пользовательский ввод) должны помечаться специальными метками доверия, чтобы оболочка обрабатывала их иначе [S7].

**Бюджеты для длительных задач.** Каждый цикл агента должен иметь лимиты: по шагам, времени, токенам, стоимости. При исчерпании бюджета оболочка должна корректно завершить выполнение и вернуть структурированный отказ [S7].

**Наблюдаемость.** Традиционного ИТ-мониторинга недостаточно: требуется глубокое семантическое наблюдение, которое фиксирует непрерывную структурированную запись процессов рассуждения, извлечения контекста и выбора инструментов [S21].

**Оценки и эвалы.** Оболочка должна включать средства тестирования агентов на безопасность, качество и специфичное для агента поведение [S24]. Это позволяет выявлять нарушения в середине траектории, а не только по конечному результату [S29].

### 2.3. Архитектурные принципы

- **Модульность как стратегия выживания.** Оболочка будет неизбежно меняться: модели, фреймворки, протоколы обновляются каждый квартал. Необходимо абстрагировать вызовы моделей за версионированными интерфейсами, закреплять версии зависимостей в CI и тестировать совместимость с новыми моделями до их релиза [S6].
- **Разделение ответственности.** Каждый компонент оболочки имеет одну ответственность; модель — лишь один узел в графе. Это упрощает замену и отладку [S27].
- **Платформа поверх оболочки.** Для масштабирования на множество команд нужна платформа, обеспечивающая долговечное исполнение(переживание сбоев и пауз), управление идентичностью агентов и централизованное управление [S30].

### 2.4. Рыночный контекст и подтверждение ценности

В 2026 году оболочка стала новым полем конкуренции. Tencent WorkBuddy достиг 8,85 млн месячных посещений на ПК, обогнав ByteDance Trae [S13]. Alibaba Qwen Office набрал 95/100 в тестах Jefferies, обойдя OpenAI Codex и Claude Cowork, несмотря на более слабую базовую модель — именно благодаря оболочке [S15]. Это подтверждает тезис, что «оболочка — это новый ров» [S15], [S8].

Кроме того, оболочка является источником данных: «The Harness is the Dataset» — траектории, которые захватывает оболочка при каждом сбое или успехе, могут использоваться для обучения следующей итерации модели [S3].

## 3. Выводы: как правильно выстроить оболочку

На основе подтверждённых практик можно предложить следующий пошаговый подход:



1. **Определите границы и принудительные ограничения.** Зафиксируйте архитектурные решения, схемы данных, ADR в машинно-читаемом виде. Это станет «скелетом» оболочки [S2].

2. **Создайте минимальную оболочку.** Начните с трёх элементов: интерфейс модели, реестр инструментов, цикл выполнения [S27]. Добавьте песочницу и постоянное хранилище состояния [S5], [S30].

3. **Встройте защиту и бюджеты.** Реализуйте многоуровневую валидацию, оценку рисков инструментов, механизм «черновик — коммит» для опасных действий и лимиты на шаги/токены/стоимость [S7], [S1].

4. **Инструментируйте наблюдаемость.** Логируйте каждый шаг, сохраняйте семантическую трассировку рассуждений и выбора инструментов [S2], [S21].

5. **Настройте оценки.** Подключите eval-инструменты для проверки безопасности и качества, включая анализ mid-trajectory нарушений [S24], [S29].

6. **Сделайте оболочку расширяемой.** Версионируйте интерфейсы вызова моделей, планируйте замену моделей и фреймворков, закрепляйте зависимости [S6].

7. **Используйте оболочку как источник данных.** Собирайте траектории успешных и неуспешных выполнений для дальнейшего улучшения и обучения [S3].



**Важно:** не обязательно строить оболочку с нуля. Существуют готовые фреймворки — LangGraph, CrewAI, Google ADK, DeepSeek Harness и другие [S8], [S31]. Однако их необходимо дорабатывать под свои сценарии: добавлять песочницу, наблюдаемость, специфические guardrails. Выбор между готовым и собственной разработкой зависит от требуемого уровня контроля и скорости изменений [S6].

Источники:
  [S1] GitHub - ai-boost/awesome-harness-engineering: Awesome list for AI agent harness engineering: tools, patterns, evals, memory, MCP, permissions, observability, and orchestration. · GitHub — https://github.com/ai-boost/awesome-harness-engineering  (high, hr)
  [S2] What Is Harness Engineering? Guide to Reliable AI Agents — https://www.agent-engineering.dev/article/harness-engineering-in-2026-the-discipline-that-makes-ai-agents-production-ready  (medium, hr)
  [S3] The importance of Agent Harness in 2026 — https://www.philschmid.de/agent-harness-2026  (medium, hr)
  [S4] Best AI Agent Harnesses: August 2026 Rankings Across the Full Agent Stack | CellCog — https://cellcog.ai/blog/best-ai-agent-harnesses  (medium, hr)
  [S5] How to Build an AI Agent in 2026: Frameworks and Working Code — https://winder.ai/how-to-build-ai-agents-2026  (medium, hr)
  [S6] Building Production-Ready AI Agents in 2026 — https://mlflow.org/articles/building-production-ready-ai-agents-in-2026  (medium, hr)
  [S7] AI Agent Best Practices: Production-Ready Harness ... — https://medium.com/@tort_mario/ai-agent-best-practices-production-ready-harness-engineering-2026-guide-c1236d713fac  (medium, hr)
  [S8] Best AI Agent Harness Tools and Frameworks 2026 - Atlan — https://atlan.com/know/best-ai-agent-harness-tools-2026  (medium, rf)
  [S9] [PDF] TENCENT ANNOUNCES 2026 SECOND QUARTER RESULTS — https://www.tencent.com/wp-content/uploads/2026/08/Tencent-Announces-2026-Second-Quarter-Results.pdf  (medium, it)
  [S10] Tencent and Alibaba Intensify AI Agent Rivalry | KuCoin — https://www.kucoin.com/news/flash/tencent-and-alibaba-intensify-ai-agent-rivalry  (medium, it)
  [S11] Alibaba, Tencent, and Baidu Turn Gaokao Guidance Into an AI Agent Battleground - Pandaily — https://pandaily.com/alibaba-tencent-baidu-gaokao-ai-agent-battle-jun2026  (medium, it)
  [S12] Huawei has new AI strategies for HarmonyOS devices in 2026 - Huawei Central — https://www.huaweicentral.com/huawei-has-new-ai-strategies-for-harmonyos-devices-in-2026  (medium, it)
  [S13] The Agent Wars: How Tencent, Alibaba, and ByteDance Are Fighting for China's AI Future | AI in China — https://www.ainchina.com/blog/china-ai-agent-wars-tencent-alibaba-bytedance-2026  (medium, it)
  [S14] Amazon Q2 2026: AWS Momentum Accelerates as AI Investment Climbs - Futurum — https://futurumgroup.com/insights/amazon-q2-2026-aws-momentum-accelerates-as-ai-investment-climbs  (medium, it)
  [S15] Alibaba AI Agent Beats OpenAI, Anthropic in Jefferies 2026 ... — https://chinabizinsider.com/qwen-office-beats-claude-and-codex-as-harness-emerges-as-ais-new-moat  (medium, it)
  [S16] How to build an AI-native company and harness AI growth | World Economic Forum — https://www.weforum.org/stories/artificial-intelligence/how-leaders-can-build-ai-native-businesses-to-capture-value  (high, consulting)
  [S17] Building the foundations for agentic AI at scale — https://www.mckinsey.com/~/media/mckinsey/business+functions/technology/our+insights/building+the+foundations+for+agentic+ai+at+scale/building-the-foundations-for-agentic-ai-at-scale_vf.pdf  (high, consulting)
  [S18] Building enterprise-ready agentic AI — https://www.mckinsey.com/about-us/new-at-mckinsey-blog/building-enterprise-ready-agentic-ai  (high, consulting)
  [S19] PwC’s agent OS: Integrate and govern enterprise AI agents: PwC — https://www.pwc.com/us/en/services/ai/agent-os.html  (high, consulting)
  [S20] Harness Reviews, Ratings & Features 2026 | Gartner Peer Insights — https://www.gartner.com/reviews/market/devops-platforms/vendor/harness  (high, consulting)
  [S21] What Infrastructure Enterprises Need to Support Agentic AI at ... — https://www.gartner.com/en/articles/infrastructure-to-support-agentic-ai-at-scale  (high, consulting)
  [S22] The AI Playbook for Financial Services — https://reports.weforum.org/docs/WEF_The_AI_Playbook_for_Financial_Services_2026.pdf  (medium, consulting)
  [S23] The AI Playbook for Financial Services — https://www.weforum.org/publications/the-ai-playbook-for-financial-services  (high, consulting)
  [S24] GitHub - VisualOps-AI/agent-eval-harness: Safety and ... — https://github.com/VisualOps-AI/agent-eval-harness  (high, hr)
  [S25] GitHub - mseeks/awesome-harness-engineering-1: Awesome list for AI agent harness engineering: tools, patterns, evals, memory, MCP, permissions, observability, and orchestration. · GitHub — https://github.com/mseeks/awesome-harness-engineering-1  (high, oss)
  [S26] awesome-harness-engineering/README.md at main - GitHub — https://github.com/ai-boost/awesome-harness-engineering/blob/main/README.md  (high, oss)
  [S27] Building an AI Agent Harness from Scratch: The Architecture Between LLM and Agent - DEV Community — https://dev.to/thedailyagent/building-an-ai-agent-harness-from-scratch-the-architecture-between-llm-and-agent-5gg6  (medium, oss)
  [S28] RyanAlberts/best-of-Agent-Harnesses - GitHub — https://github.com/RyanAlberts/best-of-Agent-Harnesses  (high, oss)
  [S29] Daily Papers - Hugging Face — https://huggingface.co/papers?q=agent+harness+design  (medium, oss)
  [S30] The Agent Harness: Why the LLM Is the Smallest Part ... — https://www.mongodb.com/company/blog/technical/agent-harness-why-llm-is-smallest-part-of-your-agent-system  (medium, oss)
  [S31] aloth/awesome-ai-agents - GitHub — https://github.com/aloth/awesome-ai-agents  (high, oss)
