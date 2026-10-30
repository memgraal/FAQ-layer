from faq_workbench.services.relevance import classify_relevance


def test_filters_greeting_without_touching_database():
    decision = classify_relevance("Здравствуйте!")
    assert decision.relevant is False
    assert decision.reason == "greeting_only"


def test_filters_small_talk_even_when_answer_mentions_products():
    decision = classify_relevance(
        "Привет! Как дела?",
        "Здравствуйте! Чем могу помочь с товаром или заказом?",
    )
    assert decision.relevant is False
    assert decision.reason == "greeting_only"


def test_filters_off_topic_question_even_when_answer_mentions_products():
    decision = classify_relevance(
        "Посоветуйте фильм на вечер.",
        "Могу помочь с вопросами о товарах.",
    )
    assert decision.relevant is False
    assert decision.reason == "no_platform_signal"


def test_filters_unrelated_question():
    assert classify_relevance("Какая погода завтра?").relevant is False


def test_accepts_platform_question_and_answer_context():
    decision = classify_relevance(
        "Работает ли сигнализация без интернета?",
        "Для этой модели нужен GSM или Wi-Fi канал.",
    )
    assert decision.relevant is True
    assert decision.score > 0


def test_accepts_component_connection_question_without_product_name():
    decision = classify_relevance(
        "Как связаны между собой компоненты?",
        "Они связаны между собой по проводу.",
    )

    assert decision.relevant is True
    assert decision.reason == "platform_signal"


def test_accepts_power_failure_question_from_question_context():
    decision = classify_relevance(
        "Что делать, если после отключения электричества система не запускается автоматически?",
        "Проверьте питание, резервный аккумулятор и настройки автоматического запуска.",
    )
    assert decision.relevant is True
