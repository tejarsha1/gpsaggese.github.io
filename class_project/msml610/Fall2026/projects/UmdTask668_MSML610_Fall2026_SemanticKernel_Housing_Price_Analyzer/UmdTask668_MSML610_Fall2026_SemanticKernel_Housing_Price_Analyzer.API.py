# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Semantic Kernel API Overview
#
# - This notebook introduces the Semantic Kernel (SK) API through the
#   `HousingAnalysis` plugin, using synthetic data and a scripted model, so it
#   runs offline with no API key
# - The pedagogical arc:
#   - Create a `Kernel` and register a plugin of `@kernel_function` methods
#   - Invoke kernel functions directly, without a model
#   - Let a `ChatCompletionAgent` choose functions automatically
#   - Inspect the execution trace, including calls SK rejects
#   - Configure a local or hosted chat model, and optionally call it live

# %%
# %load_ext autoreload
# %autoreload 2

import json
import logging

import semantic_kernel
from semantic_kernel.connectors.ai.function_choice_behavior import (
    FunctionChoiceBehavior,
)

# %%
import helpers.hnotebook as hnotebook

import UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer_utils as utils
import housing_agent
import housing_kernel
import housing_llm
from housing_plugins.housing_plugin import HousingAnalysisPlugin

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# # Part 1: Kernel and Plugin
#
# - SK connects a language model to your own code
# - The `Kernel` holds plugins: groups of Python methods marked with
#   `@kernel_function`, each with a name and a description
# - The model never runs code: it asks the kernel to call a function, and the
#   kernel runs it and returns the result
# - Here the plugin trains and explains two regression models, so every
#   number in an answer comes from Python, not from the model's memory

# %% [markdown]
# ## Cell 1.1: Load synthetic housing data

# %%
# Build a small dataset with the UCI column names; no download is needed.
X, y = utils.cell1_1_synthetic_housing_data()
print("X.shape=", X.shape)
print("y.name=", y.name)
display(X.head(3))
# Outcome: 200 rows and the 6 UCI features; the price depends only on
# distance, house age, and convenience stores.

# %% [markdown]
# ## Cell 1.2: Create a kernel and register the plugin

# %%
# The plugin takes a data loader, so the same code runs on synthetic or UCI
# data.
plugin = HousingAnalysisPlugin(
    data_loader=utils.cell1_1_synthetic_housing_data
)
# Register the plugin's kernel functions under one plugin name.
kernel = semantic_kernel.Kernel()
_ = kernel.add_plugin(plugin, plugin_name=housing_kernel.PLUGIN_NAME)
print("kernel.plugins=", list(kernel.plugins))
# Outcome: one plugin, `HousingAnalysis`. `housing_kernel.create_kernel()`
# wraps these two lines and is used in the next parts.

# %% [markdown]
# ## Cell 1.3: Inspect the functions the model can call

# %%
# The name, parameters, and description are all the model knows about each
# function.
display(utils.cell1_3_functions_frame(kernel, housing_kernel.PLUGIN_NAME))
# Outcome: 3 functions without parameters; the descriptions tell the model
# when to call each one.

# %% [markdown]
# # Part 2: Invoke Kernel Functions Directly
#
# - `kernel.invoke()` calls a function by plugin and function name, with no
#   model involved
# - SK is asynchronous: Jupyter runs `await` directly in a cell
# - This is how to test a plugin before handing it to an agent
# - Each function returns JSON, which is what the model reads

# %% [markdown]
# ## Cell 2.1: Summarize the dataset

# %%
# Invoke `dataset_summary` through the kernel.
result = await kernel.invoke(
    plugin_name=housing_kernel.PLUGIN_NAME, function_name="dataset_summary"
)
summary = json.loads(str(result))
print("summary=", summary)
# Outcome: 200 rows, 6 features, and no missing values.

# %% [markdown]
# ## Cell 2.2: Compare the two models

# %%
# Train Linear Regression and Random Forest on the same split and score them
# on the test set.
result = await kernel.invoke(
    plugin_name=housing_kernel.PLUGIN_NAME, function_name="compare_models"
)
display(utils.cell2_2_comparison_frame(str(result)).round(4))
# Outcome: Linear Regression has the lower errors and higher R2 here, since
# the synthetic price is a linear function of the features.

# %% [markdown]
# ## Cell 2.3: Explain the models

# %%
# `explain_models` reuses the models trained by `compare_models`.
result = await kernel.invoke(
    plugin_name=housing_kernel.PLUGIN_NAME, function_name="explain_models"
)
explanation = str(result)
display(utils.cell2_3_coefficients_frame(explanation).round(4))
# Outcome: the change in price per unit of each feature. The units differ
# (meters, years, degrees), so the sizes of the coefficients cannot rank
# features.

# %%
# Random Forest importances are ranked from highest to lowest.
display(utils.cell2_3_importances_frame(explanation).round(4))
# Outcome: distance to the MRT station ranks first, as built into the
# synthetic price.

# %%
# The result also carries the caveats that the model must respect.
for note in json.loads(explanation)["notes"]:
    print("-", note)
# Outcome: coefficients are not comparable across units, and importances do
# not show causation.

# %% [markdown]
# ## Cell 2.4: Results are cached per plugin

# %%
# Call each function twice on a new plugin that counts data loads.
loader = utils.CountingLoader()
cached_kernel = housing_kernel.create_kernel(
    HousingAnalysisPlugin(data_loader=loader)
)
for function_name in ["dataset_summary", "compare_models", "explain_models"] * 2:
    _ = await cached_kernel.invoke(
        plugin_name=housing_kernel.PLUGIN_NAME, function_name=function_name
    )
print("loader.calls=", loader.calls)
# Outcome: 6 function calls load the data once; the models are also trained
# once, so repeated calls return the same numbers.

# %% [markdown]
# # Part 3: Automatic Function Calling
#
# - A `ChatCompletionAgent` sends the question and the function descriptions
#   to a chat model
# - With `FunctionChoiceBehavior.Auto()`, the model answers with function
#   calls; SK runs them and sends the results back, until the model writes a
#   final answer
# - `utils.ScriptedChatService` stands in for the model: it replays fixed
#   function calls, so the run is offline and repeatable, while SK does the
#   rest for real

# %% [markdown]
# ## Cell 3.1: Create the agent

# %%
# A scripted model that first calls `compare_models`, then answers from its
# result.
service = utils.ScriptedChatService(
    [["compare_models"], utils.cell3_2_answer_best_model]
)
agent = housing_agent.create_agent(service, kernel)
behavior = agent.function_choice_behavior
print("type(behavior)=", type(behavior).__name__)
print("behavior.type_=", behavior.type_)
print(
    "behavior.maximum_auto_invoke_attempts=",
    behavior.maximum_auto_invoke_attempts,
)
print("behavior.filters=", behavior.filters)
# Outcome: `Auto` behavior, at most 5 function-calling requests per run, and
# only `HousingAnalysis` functions offered to the model.

# %%
# `FunctionChoiceBehavior.Auto()` is a plain SK object: this is the setting
# that `create_agent()` passes.
print(
    "Auto().auto_invoke_kernel_functions=",
    FunctionChoiceBehavior.Auto().auto_invoke_kernel_functions,
)
# Outcome: True, so SK invokes the chosen functions itself.

# %% [markdown]
# ## Cell 3.2: Ask a question

# %%
# The agent sends the question, runs the requested function, and returns the
# final answer.
response = await agent.get_response("Which model performs better?")
print("answer=", response.message.content)
print("service.offered_functions=", service.offered_functions)
print("service.requests=", service.requests)
# Outcome: the answer quotes the Linear Regression scores from Cell 2.2;
# the model saw all 3 functions and made 2 requests.

# %% [markdown]
# ## Cell 3.3: Read the conversation

# %%
# The thread holds every message exchanged with the model.
messages = await utils.cell3_3_thread_messages(response.thread)
display(utils.cell3_3_messages_frame(messages))
# Outcome: user question, the model's function call, the function result
# returned by SK, and the final answer.

# %% [markdown]
# # Part 4: Execution Traces
#
# - `housing_agent.run_agent()` wraps the agent and attaches an
#   `ExecutionTrace` through SK filters
# - The trace records which functions ran, in which model request, and
#   whether they succeeded
# - It also records calls that SK rejected before running them

# %% [markdown]
# ## Cell 4.1: Run a two-step request

# %%
# The scripted model calls one function per request, then answers.
service = utils.ScriptedChatService(
    [["dataset_summary"], ["compare_models"], lambda history: "Done."]
)
run_result = await housing_agent.run_agent(
    "Describe the data, then compare the models.",
    service=service,
    kernel=housing_kernel.create_kernel(plugin),
)
print("run_result.trace.function_names=", run_result.trace.function_names)
# Outcome: both functions ran, in the order the model requested them.

# %% [markdown]
# ## Cell 4.2: Inspect the executed calls

# %%
# One row per call; timings are left out so that the output is repeatable.
display(utils.cell4_2_trace_frame(run_result.trace))
# Outcome: steps 1 and 2 come from requests 0 and 1, and both have status
# `ok`.

# %% [markdown]
# ## Cell 4.3: Record a rejected call

# %%
# Replay a real Groq response: the first call passes the invalid arguments
# `{"": {}}`, and the model retries with `{}`.
service = utils.ScriptedChatService(
    [
        [("dataset_summary", '{"": {}}')],
        [("dataset_summary", "{}")],
        lambda history: "The dataset has 200 rows.",
    ]
)
run_result = await housing_agent.run_agent(
    "How many rows?",
    service=service,
    kernel=housing_kernel.create_kernel(plugin),
)
display(utils.cell4_3_attempts_frame(run_result.trace))
# Outcome: SK rejected the first call before running it and told the model
# why; the retry in request 1 was executed.

# %% [markdown]
# # Part 5: Chat Model Configuration
#
# - `housing_llm` builds an SK chat service from environment variables or a
#   `.env` file ignored by Git
# - Providers: a local Ollama server (default, free), Groq's free tier, or
#   OpenAI
# - The scripted model above is a drop-in replacement for any of them

# %% [markdown]
# ## Cell 5.1: Default local configuration

# %%
# Pass an explicit empty environment so the result does not depend on this
# machine.
config = housing_llm.load_llm_config(env={})
print("config=", config)
# Outcome: Ollama with `qwen3:4b` at the Docker host address; no API key is
# needed.

# %% [markdown]
# ## Cell 5.2: Hosted configuration hides the API key

# %%
# Use a placeholder key: the configuration keeps it but never prints it.
env = {"HOUSING_LLM_PROVIDER": "groq", "GROQ_API_KEY": "placeholder-key"}
config = housing_llm.load_llm_config(env=env)
print("config=", config)
print("'placeholder-key' in repr(config)=", "placeholder-key" in repr(config))
# Outcome: Groq with `openai/gpt-oss-120b`; the key is not in the printed
# configuration.

# %% [markdown]
# ## Cell 5.3: A missing key fails early

# %%
# Selecting Groq without a key raises before any request is sent.
try:
    housing_llm.load_llm_config(env={"HOUSING_LLM_PROVIDER": "groq"})
except ValueError as exc:
    print("ValueError:", exc)
# Outcome: a clear configuration error instead of a failed request.

# %% [markdown]
# ## Cell 5.4: Optional live call
#
# - Set `RUN_LIVE = True` to send one question to the model configured in
#   `.env` (or Ollama by default)
# - It still uses the synthetic data, and live answers vary between runs

# %%
RUN_LIVE = False
if RUN_LIVE:
    # Build the configured chat service and check that it can be reached.
    live_config = housing_llm.load_llm_config()
    if utils.cell5_4_is_llm_available(live_config):
        live_result = await housing_agent.run_agent(
            "Which model performs better on the test set?",
            service=housing_llm.create_chat_service(live_config),
            kernel=housing_kernel.create_kernel(plugin),
        )
        print("answer=", live_result.answer)
        print(live_result.trace.format())
    else:
        print("No chat model is reachable:", live_config.provider)
else:
    print("Skipped the live call: set RUN_LIVE = True to run it.")
# Outcome: skipped by default, so the notebook stays offline and repeatable.
