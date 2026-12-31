from harness.react import run_agent
from tools import registry


class FunctionCallProvider:
    def openai_tools(self):
        return registry.get_python_schema()

    def call(self, name, args):
        return registry.dispatch(name, args)


def run(question, max_steps=4):
    return run_agent(question, FunctionCallProvider(), max_steps=max_steps)
