"""
Модуль бази знань та векторного пошуку (Agentic RAG) на базі ChromaDB.
Містить 10 структурованих регламентних документів інтернет-магазину українською мовою.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from sklearn.feature_extraction.text import HashingVectorizer

# 10 регламентних документів предметної області E-Commerce (понад мінімум у 8 документів)
KNOWLEDGE_BASE_DOCUMENTS: list[dict[str, Any]] = [
    {
        "id": "policy_standard_return",
        "category": "returns",
        "title": "Стандартна політика повернення товарів (14 днів)",
        "content": (
            "Згідно із законодавством та правилами магазину, стандартний клієнт має право повернути "
            "товар належної якості протягом 14 календарних днів з моменту отримання замовлення. "
            "Товар не повинен мати слідів використання, мають бути збережені заводське пакування та пломби. "
            "При поверненні з причини 'changed_mind' (передумав) вартість зворотної доставки (120 грн) "
            "утримується із суми повернення для стандартних клієнтів."
        ),
    },
    {
        "id": "policy_vip_benefits",
        "category": "vip",
        "title": "Привілеї VIP-клієнтів щодо повернень та компенсацій",
        "content": (
            "Клієнти зі статусом VIP мають розширений термін повернення товару — до 30 календарних днів "
            "з дати доставки. Для VIP-клієнтів зворотна доставка завжди безкоштовна (0 грн утримання), "
            "навіть при поверненні з причини 'changed_mind'. Крім того, у разі затримки доставки понад 3 дні "
            "VIP-клієнт отримує додаткову компенсацію 10% від вартості замовлення у вигляді store_credit."
        ),
    },
    {
        "id": "policy_damaged_item",
        "category": "returns",
        "title": "Правила повернення та заміни пошкодженого товару",
        "content": (
            "Якщо клієнт отримав пошкоджений товар (причина 'damaged') або не той товар ('wrong_item'), "
            "магазин гарантує 100% повернення коштів без будь-яких утримань за доставку, або миттєву "
            "безкоштовну заміну за наявності товару на складі. Для пошкоджених товарів вартістю понад "
            "5000 грн додатково нараховується компенсаційний бонус 5% або пріоритетна експрес-заміна з найближчого складу."
        ),
    },
    {
        "id": "policy_non_returnable",
        "category": "restrictions",
        "title": "Категорії товарів, що не підлягають поверненню належної якості",
        "content": (
            "Товари категорій 'hygiene' (засоби гігієни), 'digital_license' (активовані цифрові ключі та ПЗ) "
            "і 'perishable' (швидкопсувні продукти) не підлягають поверненню, якщо вони належної якості "
            "(причина 'changed_mind'). Виняток — підтверджений заводський брак ('damaged') або помилка комплектації "
            "('wrong_item'), коли повернення дозволене у повному обсязі."
        ),
    },
    {
        "id": "policy_electronics_warranty",
        "category": "warranty",
        "title": "Гарантійні умови для електроніки",
        "content": (
            "Для категорії 'electronics' діє офіційна гарантія 12 місяців. Якщо несправність виявлена протягом "
            "перших 14 днів після доставки, клієнт може обрати повне повернення коштів або обмін на новий пристрій "
            "без діагностики у сервісному центрі. Після 14 днів (до 12 місяців) товар спрямовується на гарантійний "
            "ремонт строком до 14 робочих днів; якщо ремонт неможливий — здійснюється повне повернення коштів."
        ),
    },
    {
        "id": "policy_shipping_sla",
        "category": "shipping",
        "title": "Терміни доставки (SLA) та регіональні склади",
        "content": (
            "Магазин має чотири регіональні склади: Київ (kyiv — головний хаб), Львів (lviv — західний хаб), "
            "Одеса (odesa — південний хаб) та Дніпро (dnipro — центрально-східний хаб). "
            "Стандартний термін доставки: 1–2 робочі дні для Києва та Львова, 2–3 робочі дні для інших міст. "
            "Якщо доставка затримується понад 5 робочих днів (причина 'late_delivery'), клієнт має право на "
            "часткову компенсацію 15% вартості замовлення або повне скасування з поверненням коштів."
        ),
    },
    {
        "id": "policy_refund_methods",
        "category": "finance",
        "title": "Способи та терміни зарахування повернутих коштів",
        "content": (
            "Доступні три способи повернення коштів: 'original_card' (на банківську картку оплати — 1–3 банківські дні), "
            "'store_credit' (на бонусний рахунок магазину — миттєво, плюс +5% бонусу лояльності за вибір цього методу), "
            "'bank_transfer' (банківський переказ за IBAN для корпоративних замовлень — 2–5 робочих днів). "
            "Повернення на суму понад 10 000 грн обов'язково потребує верифікації старшого оператора (Human-in-the-Loop)."
        ),
    },
    {
        "id": "policy_antifraud",
        "category": "security",
        "title": "Антифрод-правила та ліміти автоматичного повернення",
        "content": (
            "Усі фінансові операції повернення коштів (process_refund) класифікуються як ризикові та проходять "
            "обов'язкове підтвердження людиною (Human-in-the-Loop). Максимальна сума однієї транзакції повернення "
            "через агентну систему становить 100 000 грн. Замовлення зі статусом 'cancelled' або 'refunded' "
            "не можуть бути повторно компенсовані для запобігання подвійному списанню."
        ),
    },
    {
        "id": "policy_exchange_process",
        "category": "returns",
        "title": "Процедура обміну товару на аналогічний",
        "content": (
            "Якщо клієнт бажає обміняти пошкоджений або невідповідний товар на новий, оператор спершу перевіряє "
            "наявність SKU на регіональних складах. Якщо основний склад тимчасово недоступний або товар закінчився, "
            "система автоматично виконує пошук на резервних складах. Обмін оформлюється лише за наявності "
            "щонайменше 1 одиниці товару в доступному залишку; інакше пропонується повне повернення коштів."
        ),
    },
    {
        "id": "policy_escalation_rules",
        "category": "support",
        "title": "Правила ескалації складних звернень та відхилених повернень",
        "content": (
            "Якщо оператор відхиляє запит на повернення коштів (reject у Human-in-the-Loop) або замовлення "
            "перевищує ліміт стандартної політики, агент зобов'язаний ввічливо пояснити клієнту причину, "
            "зафіксувати альтернативні варіанти (наприклад, гарантійний ремонт, обмін або частковий store_credit) "
            "та надати контакт старшого менеджера підтримки: escalation@shop-support.ua."
        ),
    },
]


class MultilingualCharNgramEmbeddingFunction(EmbeddingFunction[Documents]):
    """
    Швидка локальна функція ембедінгів на базі символьних та словесних n-грам (HashingVectorizer).
    Забезпечує детерміновану роботу ChromaDB українською та англійською мовами без завантаження
    зовнішніх моделей, стійка до відмінювання українських слів.
    """

    def __init__(self, n_features: int = 768) -> None:
        self.n_features = n_features
        self._char_vectorizer = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
            lowercase=True,
        )
        self._word_vectorizer = HashingVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            n_features=n_features // 3,
            alternate_sign=False,
            norm="l2",
            lowercase=True,
        )

    @staticmethod
    def name() -> str:
        """Унікальна назва функції ембедінгів для ChromaDB 1.x."""
        return "multilingual_char_ngram_hashing"

    def get_config(self) -> dict[str, Any]:
        return {"n_features": self.n_features}

    @classmethod
    def build_from_config(cls, config: dict[str, Any]) -> "MultilingualCharNgramEmbeddingFunction":
        return cls(n_features=int(config.get("n_features", 768)))

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
        texts = [str(doc) for doc in input]
        char_mat = self._char_vectorizer.transform(texts).toarray()
        word_mat = self._word_vectorizer.transform(texts).toarray()
        # Об'єднуємо символьні та словесні ознаки (з підсиленням точних термінів)
        embeddings: Embeddings = []
        for c_vec, w_vec in zip(char_mat, word_mat):
            combined = list(c_vec.astype(float)) + list((w_vec * 1.25).astype(float))
            embeddings.append(combined)
        return embeddings


class KnowledgeBase:
    """Обгортка над ChromaDB для індексації та пошуку регламентних документів магазину."""

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        collection_name: str = "ecommerce_policies",
    ) -> None:
        self.embedding_fn = MultilingualCharNgramEmbeddingFunction()
        if persist_directory is not None:
            persist_path = Path(persist_directory)
            persist_path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_path))
        else:
            self._client = chromadb.EphemeralClient()

        self.collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self._ensure_seeded()

    def _ensure_seeded(self) -> None:
        """Заповнює колекцію ChromaDB документами, якщо вона ще порожня."""
        if self.collection.count() >= len(KNOWLEDGE_BASE_DOCUMENTS):
            return
        ids = [doc["id"] for doc in KNOWLEDGE_BASE_DOCUMENTS]
        documents = [f"{doc['title']}. {doc['content']}" for doc in KNOWLEDGE_BASE_DOCUMENTS]
        metadatas = [
            {"category": doc["category"], "title": doc["title"]}
            for doc in KNOWLEDGE_BASE_DOCUMENTS
        ]
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def count(self) -> int:
        """Повертає кількість документів у векторній базі."""
        return self.collection.count()

    def search(
        self,
        query: str,
        top_k: int = 3,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Виконує векторний пошук релевантних регламентних документів у ChromaDB.

        Args:
            query: Пошуковий запит природною мовою.
            top_k: Максимальна кількість документів у відповіді.
            category: Необов'язковий фільтр за категорією регламенту.
        """
        where_filter = {"category": category} if category else None
        available = self.collection.count()
        n_results = min(max(1, top_k), available) if available > 0 else 1

        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter,
        )

        hits: list[dict[str, Any]] = []
        ids_list = results.get("ids", [[]])[0]
        docs_list = results.get("documents", [[]])[0]
        metas_list = results.get("metadatas", [[]])[0]
        dists_list = results.get("distances", [[]])[0]

        for doc_id, text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            similarity = round(max(0.0, 1.0 - float(dist)), 4)
            hits.append(
                {
                    "id": doc_id,
                    "title": meta.get("title", ""),
                    "category": meta.get("category", ""),
                    "similarity": similarity,
                    "content": text,
                }
            )
        return hits


# Глобальний лінивий екземпляр бази знань для інструменту RAG
_DEFAULT_KB: KnowledgeBase | None = None


def get_knowledge_base(persist_directory: str | Path | None = None) -> KnowledgeBase:
    """Повертає глобальний (або новий персистентний) екземпляр KnowledgeBase."""
    global _DEFAULT_KB
    if persist_directory is not None:
        return KnowledgeBase(persist_directory=persist_directory)
    if _DEFAULT_KB is None:
        _DEFAULT_KB = KnowledgeBase(persist_directory=None)
    return _DEFAULT_KB
