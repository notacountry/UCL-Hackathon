from abc import abstractmethod
from typing import Any

class Agent:
    @abstractmethod
    def sendPrompt(self, prompt: str) -> Any:
        pass

    @abstractmethod
    def receiveResponse(self) -> Any:
        pass