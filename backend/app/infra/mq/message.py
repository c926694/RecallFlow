from dataclasses import dataclass


@dataclass(slots=True)
class MQMessage:
    message_id: str
    topic: str
    payload: str
    trace_id: str = ""
