# TradingAgents/graph/trading_graph.py

import os
from pathlib import Path
import json
from datetime import date
from typing import Dict, Any, Tuple, List, Optional

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.prebuilt import ToolNode

from tradingagents.agents import *
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.agents.utils.memory import FinancialSituationMemory
from tradingagents.agents.utils.agent_states import (
    AgentState,
    InvestDebateState,
    RiskDebateState,
)
from tradingagents.dataflows.config import set_config

# Import the new abstract tool methods from agent_utils
from tradingagents.agents.utils.agent_utils import (
    get_stock_data,
    get_indicators,
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement,
    get_news,
    get_insider_sentiment,
    get_insider_transactions,
    get_global_news
)

from .conditional_logic import ConditionalLogic
from .setup import GraphSetup
from .propagation import Propagator
from .reflection import Reflector
from .signal_processing import SignalProcessor


class TradingAgentsGraph:
    """Main class that orchestrates the trading agents framework."""

    def __init__(
        self,
        selected_analysts=["market", "social", "news", "fundamentals"],
        debug=False,
        config: Dict[str, Any] = None,
    ):
        """Initialize the trading agents graph and components.

        Args:
            selected_analysts: List of analyst types to include
            debug: Whether to run in debug mode
            config: Configuration dictionary. If None, uses default config
        """
        self.debug = debug
        self.config = config or DEFAULT_CONFIG

        # Update the interface's config
        set_config(self.config)

        # Create necessary directories
        os.makedirs(
            os.path.join(self.config["project_dir"], "dataflows/data_cache"),
            exist_ok=True,
        )

        provider = self.config["llm_provider"].lower()
        backend_url = self.config.get("backend_url")

        def ensure_v1_suffix(url: Optional[str], fallback: str) -> str:
            """Ensure OpenAI-compatible endpoints include /v1."""
            base = url or fallback
            base = base.rstrip("/")
            if not base.endswith("/v1"):
                base = f"{base}/v1"
            return base

        # Get temperature settings from config (3-tier system)
        retrieval_temp = self.config.get("retrieval_temperature", 0.1)
        exploration_temp = self.config.get("exploration_temperature", 0.5)
        decision_temp = self.config.get("decision_temperature", 0.0)
        max_output_tokens = self.config.get("max_output_tokens")
        quick_model = self.config["quick_think_llm"]
        exploration_model = self.config.get("exploration_think_llm") or quick_model
        deep_model = self.config["deep_think_llm"]

        # Initialize LLMs with 3-tier temperature system:
        #   - retrieval_llm: Analysts (data fetching) - low temp for stable input
        #   - exploration_llm: Bull/Bear/Debators/Trader - configurable temp for opinion generation
        #   - decision_llm: Research Manager/Risk Judge - low temp for reproducible decisions
        if provider in ("openai", "ollama", "openrouter"):
            api_key = os.getenv("OPENAI_API_KEY")
            if provider == "openrouter":
                api_key = os.getenv("OPENROUTER_API_KEY") or api_key
            default_url = {
                "openai": "https://api.openai.com/v1",
                "ollama": "http://localhost:11434/v1",
                "openrouter": "https://openrouter.ai/api/v1",
            }[provider]
            base_url = ensure_v1_suffix(backend_url, default_url)
            llm_kwargs = {}
            if isinstance(max_output_tokens, int) and max_output_tokens > 0:
                llm_kwargs["max_tokens"] = max_output_tokens
            self.retrieval_llm = ChatOpenAI(
                model=quick_model,
                base_url=base_url,
                api_key=api_key,
                temperature=retrieval_temp,
                **llm_kwargs,
            )
            self.exploration_llm = ChatOpenAI(
                model=exploration_model,
                base_url=base_url,
                api_key=api_key,
                temperature=exploration_temp,
                **llm_kwargs,
            )
            self.decision_llm = ChatOpenAI(
                model=deep_model,
                base_url=base_url,
                api_key=api_key,
                temperature=decision_temp,
                **llm_kwargs,
            )
        elif provider == "deepseek":
            # DeepSeek follows the OpenAI-compatible API surface
            api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
            deepseek_url = ensure_v1_suffix(
                backend_url if backend_url and "deepseek" in backend_url else None,
                "https://api.deepseek.com/v1",
            )
            llm_kwargs = {}
            if isinstance(max_output_tokens, int) and max_output_tokens > 0:
                llm_kwargs["max_tokens"] = max_output_tokens
            retrieval_kwargs = dict(llm_kwargs)
            if bool(self.config.get("deepseek_disable_thinking_for_tools", True)):
                retrieval_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            self.retrieval_llm = ChatOpenAI(
                model=quick_model,
                base_url=deepseek_url,
                api_key=api_key,
                temperature=retrieval_temp,
                **retrieval_kwargs,
            )
            self.exploration_llm = ChatOpenAI(
                model=exploration_model,
                base_url=deepseek_url,
                api_key=api_key,
                temperature=exploration_temp,
                **llm_kwargs,
            )
            self.decision_llm = ChatOpenAI(
                model=deep_model,
                base_url=deepseek_url,
                api_key=api_key,
                temperature=decision_temp,
                **llm_kwargs,
            )
        elif provider == "anthropic":
            llm_kwargs = {}
            if isinstance(max_output_tokens, int) and max_output_tokens > 0:
                llm_kwargs["max_tokens"] = max_output_tokens
            self.retrieval_llm = ChatAnthropic(
                model=quick_model,
                base_url=backend_url,
                temperature=retrieval_temp,
                **llm_kwargs,
            )
            self.exploration_llm = ChatAnthropic(
                model=exploration_model,
                base_url=backend_url,
                temperature=exploration_temp,
                **llm_kwargs,
            )
            self.decision_llm = ChatAnthropic(
                model=deep_model,
                base_url=backend_url,
                temperature=decision_temp,
                **llm_kwargs,
            )
        elif provider in ("google", "gemini"):
            gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            llm_kwargs = {}
            if isinstance(max_output_tokens, int) and max_output_tokens > 0:
                llm_kwargs["max_output_tokens"] = max_output_tokens
            self.retrieval_llm = ChatGoogleGenerativeAI(
                model=quick_model,
                api_key=gemini_api_key,
                temperature=retrieval_temp,
                **llm_kwargs,
            )
            self.exploration_llm = ChatGoogleGenerativeAI(
                model=exploration_model,
                api_key=gemini_api_key,
                temperature=exploration_temp,
                **llm_kwargs,
            )
            self.decision_llm = ChatGoogleGenerativeAI(
                model=deep_model,
                api_key=gemini_api_key,
                temperature=decision_temp,
                **llm_kwargs,
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {self.config['llm_provider']}")

        # Backward compatibility aliases
        self.quick_thinking_llm = self.retrieval_llm
        self.deep_thinking_llm = self.decision_llm
        
        # Initialize memories (use run_id suffix for isolation in batch runs)
        memory_suffix = f"_{self.config.get('run_id')}" if self.config.get('run_id') else ""
        self.bull_memory = FinancialSituationMemory(f"bull_memory{memory_suffix}", self.config)
        self.bear_memory = FinancialSituationMemory(f"bear_memory{memory_suffix}", self.config)
        self.trader_memory = FinancialSituationMemory(f"trader_memory{memory_suffix}", self.config)
        self.invest_judge_memory = FinancialSituationMemory(f"invest_judge_memory{memory_suffix}", self.config)
        self.risk_manager_memory = FinancialSituationMemory(f"risk_manager_memory{memory_suffix}", self.config)

        # Create tool nodes
        self.tool_nodes = self._create_tool_nodes()

        # Initialize components
        self.conditional_logic = ConditionalLogic()
        self.graph_setup = GraphSetup(
            self.retrieval_llm,              # Tier 1: Analysts
            self.exploration_llm,            # Tier 2: Bull/Bear/Debators/Trader
            self.decision_llm,               # Tier 3: Research Manager/Risk Judge
            self.tool_nodes,
            self.bull_memory,
            self.bear_memory,
            self.trader_memory,
            self.invest_judge_memory,
            self.risk_manager_memory,
            self.conditional_logic,
        )

        self.propagator = Propagator()
        self.reflector = Reflector(self.retrieval_llm)
        self.signal_processor = SignalProcessor(self.retrieval_llm)

        # State tracking
        self.curr_state = None
        self.ticker = None
        self.log_states_dict = {}  # date to full state dict

        # Set up the graph
        self.graph = self.graph_setup.setup_graph(selected_analysts)

    def _create_tool_nodes(self) -> Dict[str, ToolNode]:
        """Create tool nodes for different data sources using abstract methods."""
        return {
            "market": ToolNode(
                [
                    # Core stock data tools
                    get_stock_data,
                    # Technical indicators
                    get_indicators,
                ]
            ),
            "social": ToolNode(
                [
                    # News tools for social media analysis
                    get_news,
                ]
            ),
            "news": ToolNode(
                [
                    # News and insider information
                    get_news,
                    get_global_news,
                    get_insider_sentiment,
                    get_insider_transactions,
                ]
            ),
            "fundamentals": ToolNode(
                [
                    # Fundamental analysis tools
                    get_fundamentals,
                    get_balance_sheet,
                    get_cashflow,
                    get_income_statement,
                ]
            ),
        }

    def propagate(self, company_name, trade_date):
        """Run the trading agents graph for a company on a specific date."""

        self.ticker = company_name

        # Initialize state
        init_agent_state = self.propagator.create_initial_state(
            company_name, trade_date
        )
        args = self.propagator.get_graph_args()

        if self.debug:
            # Debug mode with tracing
            trace = []
            for chunk in self.graph.stream(init_agent_state, **args):
                if len(chunk["messages"]) == 0:
                    pass
                else:
                    chunk["messages"][-1].pretty_print()
                    trace.append(chunk)

            final_state = trace[-1]
        else:
            # Standard mode without tracing
            final_state = self.graph.invoke(init_agent_state, **args)

        # Store current state for reflection
        self.curr_state = final_state

        # Log state
        self._log_state(trade_date, final_state)

        # Return decision and processed signal
        return final_state, self.process_signal(final_state["final_trade_decision"])

    def _log_state(self, trade_date, final_state):
        """Log the final state to a JSON file."""
        self.log_states_dict[str(trade_date)] = {
            "company_of_interest": final_state["company_of_interest"],
            "trade_date": final_state["trade_date"],
            "market_report": final_state["market_report"],
            "sentiment_report": final_state["sentiment_report"],
            "news_report": final_state["news_report"],
            "fundamentals_report": final_state["fundamentals_report"],
            "investment_debate_state": {
                "bull_history": final_state["investment_debate_state"]["bull_history"],
                "bear_history": final_state["investment_debate_state"]["bear_history"],
                "history": final_state["investment_debate_state"]["history"],
                "current_response": final_state["investment_debate_state"][
                    "current_response"
                ],
                "judge_decision": final_state["investment_debate_state"][
                    "judge_decision"
                ],
            },
            "trader_investment_decision": final_state["trader_investment_plan"],
            "risk_debate_state": {
                "risky_history": final_state["risk_debate_state"]["risky_history"],
                "safe_history": final_state["risk_debate_state"]["safe_history"],
                "neutral_history": final_state["risk_debate_state"]["neutral_history"],
                "history": final_state["risk_debate_state"]["history"],
                "judge_decision": final_state["risk_debate_state"]["judge_decision"],
            },
            "investment_plan": final_state["investment_plan"],
            "final_trade_decision": final_state["final_trade_decision"],
        }

        # Save to file
        directory = Path(f"eval_results/{self.ticker}/TradingAgentsStrategy_logs/")
        directory.mkdir(parents=True, exist_ok=True)

        with open(
            f"eval_results/{self.ticker}/TradingAgentsStrategy_logs/full_states_log_{trade_date}.json",
            "w",
        ) as f:
            json.dump(self.log_states_dict, f, indent=4)

    def reflect_and_remember(self, returns_losses):
        """Reflect on decisions and update memory based on returns."""
        self.reflector.reflect_bull_researcher(
            self.curr_state, returns_losses, self.bull_memory
        )
        self.reflector.reflect_bear_researcher(
            self.curr_state, returns_losses, self.bear_memory
        )
        self.reflector.reflect_trader(
            self.curr_state, returns_losses, self.trader_memory
        )
        self.reflector.reflect_invest_judge(
            self.curr_state, returns_losses, self.invest_judge_memory
        )
        self.reflector.reflect_risk_manager(
            self.curr_state, returns_losses, self.risk_manager_memory
        )

    def process_signal(self, full_signal):
        """Process a signal to extract the core decision."""
        return self.signal_processor.process_signal(full_signal)

    def cleanup(self):
        """Clean up ChromaDB collections to free memory."""
        for memory in [
            self.bull_memory,
            self.bear_memory,
            self.trader_memory,
            self.invest_judge_memory,
            self.risk_manager_memory,
        ]:
            memory.cleanup()
