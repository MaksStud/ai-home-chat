"""
Пакет LangGraph-графа агента нерухомості.

Експортує :class:`RealEstateGraph` — граф декомпозиції запиту, паралельного RAG-пошуку з циклом уточнення,
формування фінальної відповіді та перевірки її на галюцинації.
"""
from agent.service.graph.builder import RealEstateGraph

__all__ = ["RealEstateGraph"]
