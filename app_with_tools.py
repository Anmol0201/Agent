import json
import asyncio
from typing import List, Dict, Any, Optional, Callable
import httpx
import os
from dotenv import load_dotenv
import re
import math

# Load environment variables from .env file
load_dotenv()


class ToolRegistry:
    """Registry for managing available tools"""
    
    def __init__(self):
        self.tools = {}
    
    def register(self, name: str, func: Callable, description: str, parameters: Dict[str, str]):
        """Register a new tool"""
        self.tools[name] = {
            "function": func,
            "description": description,
            "parameters": parameters
        }
    
    def get_tool_descriptions(self) -> str:
        """Get formatted descriptions of all tools"""
        descriptions = []
        for name, info in self.tools.items():
            params = ", ".join([f"{k}: {v}" for k, v in info["parameters"].items()])
            descriptions.append(f"- **{name}**: {info['description']}\n  Parameters: {params}")
        return "\n".join(descriptions)
    
    def execute_tool(self, name: str, **kwargs) -> str:
        """Execute a tool by name"""
        if name not in self.tools:
            return f"Error: Tool '{name}' not found"
        
        try:
            return self.tools[name]["function"](**kwargs)
        except Exception as e:
            return f"Error executing tool '{name}': {str(e)}"


class SelfImprovingAgentWithTools:
    """A self-improving agent with tool usage capabilities"""
    
    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("API key is missing. Please provide a valid Groq API key.")
        self.api_key = api_key
        self.base_url = "https://api.groq.com/openai/v1/chat/completions"
        self.model = "llama-3.3-70b-versatile"
        self.max_iterations = 2
        self.conversation_history = []
        
        # Initialize tool registry
        self.tools = ToolRegistry()
        self._register_default_tools()
    
    def _register_default_tools(self):
        """Register default tools"""
        
        # Calculator Tool
        def calculator(expression: str) -> str:
            """Safely evaluate mathematical expressions"""
            try:
                # Remove any potentially dangerous characters
                safe_expr = re.sub(r'[^0-9+\-*/().\s]', '', expression)
                # Use eval with restricted namespace for safety
                result = eval(safe_expr, {"__builtins__": {}}, {
                    "abs": abs, "round": round, "min": min, "max": max,
                    "sum": sum, "pow": pow, "sqrt": math.sqrt,
                    "sin": math.sin, "cos": math.cos, "tan": math.tan,
                    "pi": math.pi, "e": math.e
                })
                return f"Result: {result}"
            except Exception as e:
                return f"Calculation error: {str(e)}"
        
        self.tools.register(
            name="calculator",
            func=calculator,
            description="Perform mathematical calculations. Supports basic operations (+, -, *, /, **) and functions (sqrt, sin, cos, tan, abs, round, min, max, sum, pow). Also supports pi and e constants.",
            parameters={"expression": "mathematical expression to evaluate (e.g., '2 + 2', 'sqrt(16)', 'pi * 2')"}
        )
        
        # Code Executor Tool
        def code_executor(code: str) -> str:
            """Execute simple Python code snippets"""
            try:
                # Create a restricted execution environment
                local_vars = {}
                exec_globals = {
                    "__builtins__": {
                        "print": print, "len": len, "range": range, "str": str,
                        "int": int, "float": float, "list": list, "dict": dict,
                        "sum": sum, "min": min, "max": max, "abs": abs, "round": round
                    }
                }
                
                # Capture print output
                from io import StringIO
                import sys
                old_stdout = sys.stdout
                sys.stdout = StringIO()
                
                exec(code, exec_globals, local_vars)
                
                output = sys.stdout.getvalue()
                sys.stdout = old_stdout
                
                return output if output else "Code executed successfully (no output)"
            except Exception as e:
                return f"Execution error: {str(e)}"
        
        self.tools.register(
            name="code_executor",
            func=code_executor,
            description="Execute simple Python code snippets. Useful for data processing, string manipulation, list operations, etc. Supports basic Python built-ins.",
            parameters={"code": "Python code to execute (e.g., 'print([x**2 for x in range(5)])')"}
        )
        
        # Text Analyzer Tool
        def text_analyzer(text: str, operation: str = "wordcount") -> str:
            """Analyze text properties"""
            operations = {
                "wordcount": lambda t: f"Word count: {len(t.split())}",
                "charcount": lambda t: f"Character count: {len(t)}",
                "linecount": lambda t: f"Line count: {len(t.splitlines())}",
                "uppercase": lambda t: f"Uppercase text: {t.upper()}",
                "lowercase": lambda t: f"Lowercase text: {t.lower()}",
                "reverse": lambda t: f"Reversed text: {t[::-1]}"
            }
            
            if operation not in operations:
                return f"Error: Unknown operation. Available: {', '.join(operations.keys())}"
            
            return operations[operation](text)
        
        self.tools.register(
            name="text_analyzer",
            func=text_analyzer,
            description="Analyze and transform text. Operations: wordcount, charcount, linecount, uppercase, lowercase, reverse",
            parameters={
                "text": "text to analyze",
                "operation": "operation to perform (default: wordcount)"
            }
        )
    
    async def call_llm(self, messages: List[Dict], temperature: float = 0.7, max_retries: int = 3) -> str:
        """Make an API call to Groq with rate limit handling"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 2000
        }
        
        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    response = await client.post(
                        self.base_url,
                        headers=headers,
                        json=payload
                    )
                    response.raise_for_status()
                    result = response.json()
                    return result["choices"][0]["message"]["content"]
                    
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    print(f"⚠️  Rate limit hit (attempt {attempt + 1}/{max_retries})")
                    error_msg = e.response.json().get("error", {}).get("message", "")
                    if "Please try again in" in error_msg:
                        try:
                            wait_time = float(error_msg.split("Please try again in")[1].split("s")[0].strip())
                            print(f"⏳ Waiting {wait_time:.1f} seconds...")
                            await asyncio.sleep(wait_time + 1)
                        except:
                            wait_time = 10 * (2 ** attempt)
                            print(f"⏳ Waiting {wait_time} seconds (exponential backoff)...")
                            await asyncio.sleep(wait_time)
                    else:
                        wait_time = 5 * (2 ** attempt)
                        print(f"⏳ Waiting {wait_time} seconds...")
                        await asyncio.sleep(wait_time)
                    
                    if attempt == max_retries - 1:
                        print("❌ Rate limit persists, using fallback response")
                        if temperature < 0.5:
                            return '{"overall_score": 75, "strengths": ["Good response"], "weaknesses": ["Rate limited"], "specific_improvements": ["Try again later"], "is_satisfactory": false, "tool_calls": []}'
                        else:
                            return "I apologize, but I'm currently rate limited. Please try again in a few minutes."
                    continue
                    
                elif e.response.status_code >= 500:
                    wait_time = 2 ** attempt
                    print(f"🔄 Server error (attempt {attempt + 1}/{max_retries}), retrying in {wait_time}s...")
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    print(f"❌ API Error: {e}")
                    if temperature < 0.5:
                        return '{"overall_score": 75, "strengths": ["Good response"], "weaknesses": ["API error"], "specific_improvements": ["Try again later"], "is_satisfactory": false, "tool_calls": []}'
                    else:
                        return "I apologize, but I'm experiencing technical difficulties. Please try again later."
                    
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
                if attempt == max_retries - 1:
                    if temperature < 0.5:
                        return '{"overall_score": 75, "strengths": ["Good response"], "weaknesses": ["Connection error"], "specific_improvements": ["Try again later"], "is_satisfactory": false, "tool_calls": []}'
                    else:
                        return "I apologize, but I'm experiencing connection issues. Please try again later."
                wait_time = 2 ** attempt
                print(f"🔄 Retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
        
        return "Error: Unable to generate response after multiple attempts."

    async def generate_initial_response(self, query: str) -> str:
        """Generate the initial response to user query with potential tool usage"""
        
        # First, ask LLM if it needs to use any tools
        tool_selection_prompt = f"""You are an AI assistant with access to tools. Analyze the user query and determine if you need to use any tools.

USER QUERY: {query}

AVAILABLE TOOLS:
{self.tools.get_tool_descriptions()}

If you need to use tools, respond with JSON format:
{{
    "needs_tools": true,
    "tool_calls": [
        {{"tool": "tool_name", "parameters": {{"param1": "value1"}}}}
    ],
    "reasoning": "why these tools are needed"
}}

If no tools are needed, respond with:
{{
    "needs_tools": false,
    "reasoning": "why no tools are needed"
}}"""

        messages = [
            {"role": "system", "content": "You are a helpful AI assistant that can use tools when necessary."},
            {"role": "user", "content": tool_selection_prompt}
        ]
        
        print("🤖 Analyzing query and checking for tool needs...")
        tool_decision = await self.call_llm(messages, temperature=0.3)
        
        # Parse tool decision
        tool_results = []
        try:
            if "```json" in tool_decision:
                tool_decision = tool_decision.split("```json")[1].split("```")[0].strip()
            decision = json.loads(tool_decision)
            
            if decision.get("needs_tools", False):
                print(f"🛠️  Tools needed: {decision.get('reasoning', 'No reason provided')}")
                
                for tool_call in decision.get("tool_calls", []):
                    tool_name = tool_call.get("tool")
                    params = tool_call.get("parameters", {})
                    
                    print(f"🔧 Executing tool: {tool_name}")
                    result = self.tools.execute_tool(tool_name, **params)
                    print(f"✅ Tool result: {result[:100]}...")
                    
                    tool_results.append({
                        "tool": tool_name,
                        "result": result
                    })
            else:
                print(f"📝 No tools needed: {decision.get('reasoning', 'Direct response')}")
        except:
            print("📝 Proceeding without tools")
        
        # Now generate the actual response with tool results if any
        response_prompt = f"""Answer the following query clearly and comprehensively.

USER QUERY: {query}"""

        if tool_results:
            tool_context = "\n".join([f"Tool '{tr['tool']}' returned: {tr['result']}" for tr in tool_results])
            response_prompt += f"\n\nTOOL RESULTS:\n{tool_context}\n\nUse the tool results to provide an accurate and detailed answer."
        
        messages = [
            {"role": "system", "content": "You are a helpful AI assistant. Provide clear, accurate, and comprehensive answers."},
            {"role": "user", "content": response_prompt}
        ]
        
        print("🤖 Generating initial response...")
        response = await self.call_llm(messages, temperature=0.7)
        print(f"✅ Initial response generated ({len(response)} chars)")
        return response
    
    async def critique_response(self, query: str, response: str, iteration: int) -> Dict[str, Any]:
        """Critique the current response and identify improvements"""
        critique_prompt = f"""You are a critical evaluator. Analyze the following response to a user query and provide constructive criticism.

USER QUERY: {query}

CURRENT RESPONSE:
{response}

Evaluate the response on these dimensions:
1. **Accuracy**: Is the information correct and factual?
2. **Completeness**: Does it fully address all parts of the query?
3. **Clarity**: Is it easy to understand and well-structured?
4. **Relevance**: Does it stay on topic without irrelevant details?
5. **Depth**: Does it provide sufficient detail, examples, and context?

Provide your evaluation in a valid JSON format:
{{
    "overall_score": 0-100,
    "strengths": ["Identified strength 1", "Identified strength 2"],
    "weaknesses": ["Identified weakness 1", "Identified weakness 2"],
    "specific_improvements": ["Suggestion for improvement 1", "Suggestion for improvement 2"],
    "is_satisfactory": true/false
}}

Be critical but constructive. A score of 95 or above means the response is excellent and needs no further changes."""

        messages = [
            {"role": "system", "content": "You are an expert critic who evaluates responses objectively. Return only valid JSON."},
            {"role": "user", "content": critique_prompt}
        ]
        
        critique_response_str = await self.call_llm(messages, temperature=0.3)
        
        try:
            if "```json" in critique_response_str:
                json_part = critique_response_str.split("```json")[1].split("```")[0].strip()
            else:
                json_part = critique_response_str.strip()
            
            critique = json.loads(json_part)
            return critique
        except (json.JSONDecodeError, IndexError) as e:
            print(f"❌ Failed to parse critique JSON: {e}")
            return {
                "overall_score": 75, "strengths": ["Basic response"], "weaknesses": ["Could be improved"],
                "specific_improvements": ["Add more detail"], "is_satisfactory": False
            }

    async def improve_response(self, query: str, previous_response: str, critique: Dict[str, Any]) -> str:
        """Generate an improved response based on critique"""
        improvement_prompt = f"""You are an expert assistant tasked with improving a previous response based on critical feedback.

USER QUERY: {query}

PREVIOUS RESPONSE:
{previous_response}

CRITIQUE RECEIVED:
- Score: {critique.get('overall_score', 'N/A')}/100
- Strengths to Keep: {', '.join(critique.get('strengths', ['None']))}
- Weaknesses to Fix: {', '.join(critique.get('weaknesses', ['None']))}
- Specific Improvements to Make: {', '.join(critique.get('specific_improvements', ['None']))}

Your task is to generate a new, improved response that:
1. Retains all the strengths of the previous version.
2. Directly addresses and corrects ALL the identified weaknesses.
3. Implements the specific improvements suggested in the critique.
4. Is more comprehensive, accurate, and helpful overall.

Generate the full, improved response now:"""

        messages = [
            {"role": "system", "content": "You are an expert assistant who excels at refining and improving text based on constructive feedback."},
            {"role": "user", "content": improvement_prompt}
        ]
        
        print("🔧 Generating improved response...")
        improved = await self.call_llm(messages, temperature=0.7)
        print(f"✅ Improved response generated ({len(improved)} chars)")
        return improved
    
    async def self_improve(self, query: str) -> Dict[str, Any]:
        """Main self-improvement loop with tool support"""
        print(f"\n{'='*60}")
        print(f"🎯 QUERY: {query}")
        print(f"{'='*60}")

        current_response = await self.generate_initial_response(query)
        improvement_history = []
        final_response = current_response
        final_score = 0

        for iteration in range(1, self.max_iterations + 1):
            critique = await self.critique_response(query, current_response, iteration)
            
            improvement_history.append({
                "iteration": iteration,
                "response": current_response,
                "critique": critique,
                "score": critique.get("overall_score")
            })

            final_response = current_response
            final_score = critique.get("overall_score", 0)

            if critique.get("is_satisfactory", False) and final_score >= 95:
                print(f"\n✨ Response is satisfactory! Stopping at iteration {iteration}.")
                break
            
            if iteration < self.max_iterations:
                current_response = await self.improve_response(query, current_response, critique)
            else:
                print("\n🏁 Reached max iterations. Final response is the last one generated.")
        
        return {
            "query": query,
            "final_response": final_response,
            "improvement_history": improvement_history,
            "final_score": final_score,
            "total_iterations": len(improvement_history)
        }
    
    async def chat(self, user_input: str) -> str:
        """Interactive chat interface with self-improvement and tools"""
        result = await self.self_improve(user_input)
        
        print(f"\n{'='*60}")
        print("📈 IMPROVEMENT JOURNEY")
        print(f"{'='*60}\n")
        
        for entry in result["improvement_history"]:
            print(f"{'─'*60}")
            print(f"📍 ITERATION {entry['iteration']}")
            print(f"{'─'*60}")
            
            print(f"\n💬 Response:")
            print(f"{entry['response'][:500]}{'...' if len(entry['response']) > 500 else ''}")
            
            if entry['iteration'] < result['total_iterations']:
                print("\n🔧 Action: Improving response...")
            
            print("\n")
        
        print(f"{'='*60}")
        print(f"🔄 TOTAL ITERATIONS: {result['total_iterations']}")
        print(f"{'='*60}\n")
        
        print("🤖 FINAL REFINED RESPONSE:")
        print(f"{'─'*60}")
        print(result["final_response"])
        print(f"{'─'*60}\n")
        
        return result["final_response"]


async def main():
    """Main function to run the self-improving agent with tools"""
    api_key = os.getenv('GROQ_API_KEY')
    
    if not api_key:
        print("\n🔑 Groq API Key Required")
        print("="*50)
        print("Please set the GROQ_API_KEY in your .env file")
        print("Example .env file:")
        print("GROQ_API_KEY=your_api_key_here")
        print("="*50)
        return
    
    agent = SelfImprovingAgentWithTools(api_key)
    
    print("\n" + "="*60)
    print("🚀 SELF-IMPROVING AI AGENT WITH TOOLS")
    print("="*60)
    print("💡 This agent critiques and improves its own responses!")
    print("🛠️  Available tools: calculator, code_executor, text_analyzer")
    print("📊 You'll see the full improvement journey for each query")
    print("💬 Type 'quit' or 'exit' to stop\n")
    print("="*60 + "\n")
    
    # Show example queries
    print("📝 Example queries that use tools:")
    print("  • What is 15% of 250? (uses calculator)")
    print("  • Calculate sqrt(144) + 10^2 (uses calculator)")
    print("  • Count words in 'Hello World from AI' (uses text_analyzer)")
    print("  • Run code: print([x**2 for x in range(5)]) (uses code_executor)")
    print()
    
    try:
        while True:
            user_input = input("\n🙋 You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thanks for chatting! Goodbye!\n")
                break
            
            if not user_input:
                print("⚠️  Please enter a question or message.")
                continue
            
            await agent.chat(user_input)
    
    except KeyboardInterrupt:
        print("\n\n👋 Thanks for chatting! Goodbye!\n")
    except ValueError as e:
        print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    asyncio.run(main())
