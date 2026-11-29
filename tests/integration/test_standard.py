"""Official langchain-tests 1.2.0 retriever contract: no xfails or overrides."""

import pytest
from langchain_tests.integration_tests.retrievers import RetrieversIntegrationTests

from langchain_raglineage import RAGLineageRetriever


class TestStandardRetriever(RetrieversIntegrationTests):
    @pytest.fixture(autouse=True)
    def setup_engine(self, engine):
        self.engine = engine

    @property
    def retriever_constructor(self):
        return RAGLineageRetriever

    @property
    def retriever_constructor_params(self):
        return {"engine": self.engine}

    @property
    def retriever_query_example(self):
        return "policy"

    @property
    def num_results_arg_name(self):
        return "top_k"
