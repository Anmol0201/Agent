import json
import asyncio
from typing import List, Dict, Any, Optional
import httpx
import os
import os # Recommended for handling API keys

class SelfImprovingAgent:
    """A self-improving agent that critiques and refines its own responses"""
    
    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("API key is missing. Please provide a valid Groq API key.")
        self.api_key = api_key
        self.base_url = "https://api.groq.com/openai/v1/chat/completions"
        self.model = "llama-3.3-70b-versatile"  # Updated to supported model
        self.max_iterations = 2  # Reduced to save tokens and avoid rate limits
        self.conversation_history = []
        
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
            "max_tokens": 2000  # Reduced to save tokens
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
                    # Rate limit exceeded
                    print(f"⚠️  Rate limit hit (attempt {attempt + 1}/{max_retries})")
                    
                    # Try to extract wait time from error message
                    error_msg = e.response.json().get("error", {}).get("message", "")
                    if "Please try again in" in error_msg:
                        try:
                            wait_time = float(error_msg.split("Please try again in")[1].split("s")[0].strip())
                            print(f"⏳ Waiting {wait_time:.1f} seconds...")
                            await asyncio.sleep(wait_time + 1)  # Add 1 second buffer
                        except:
                            # Fallback wait time
                            wait_time = 10 * (2 ** attempt)  # Exponential backoff
                            print(f"⏳ Waiting {wait_time} seconds (exponential backoff)...")
                            await asyncio.sleep(wait_time)
                    else:
                        # Fallback for other rate limit errors
                        wait_time = 5 * (2 ** attempt)
                        print(f"⏳ Waiting {wait_time} seconds...")
                        await asyncio.sleep(wait_time)
                    
                    if attempt == max_retries - 1:
                        # Last attempt failed, return fallback
                        print("❌ Rate limit persists, using fallback response")
                        if temperature < 0.5:
                            return '{"overall_score": 75, "strengths": ["Good response"], "weaknesses": ["Rate limited"], "specific_improvements": ["Try again later"], "is_satisfactory": false}'
                        else:
                            return "I apologize, but I'm currently rate limited. Here's a basic response to your query: " + messages[-1]["content"] + ". Please try again in a few minutes."
                    continue
                    
                elif e.response.status_code >= 500:
                    # Server error, retry with backoff
                    wait_time = 2 ** attempt
                    print(f"🔄 Server error (attempt {attempt + 1}/{max_retries}), retrying in {wait_time}s...")
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    # Other client errors, don't retry
                    print(f"❌ API Error: {e}")
                    print(f"Response: {e.response.text}")
                    if temperature < 0.5:
                        return '{"overall_score": 75, "strengths": ["Good response"], "weaknesses": ["API error"], "specific_improvements": ["Try again later"], "is_satisfactory": false}'
                    else:
                        return "I apologize, but I'm experiencing technical difficulties. Here's a basic response to your query: " + messages[-1]["content"] + ". Please try again later."
                    
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
                if attempt == max_retries - 1:
                    if temperature < 0.5:
                        return '{"overall_score": 75, "strengths": ["Good response"], "weaknesses": ["Connection error"], "specific_improvements": ["Try again later"], "is_satisfactory": false}'
                    else:
                        return "I apologize, but I'm experiencing connection issues. Here's a basic response to your query: " + messages[-1]["content"] + ". Please try again later."
                wait_time = 2 ** attempt
                print(f"🔄 Retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
        
        # Should not reach here, but fallback just in case
        return "Error: Unable to generate response after multiple attempts."

    async def generate_initial_response(self, query: str) -> str:
        """Generate the initial response to user query"""
        messages = [
            {
                "role": "system",
                "content": "You are a helpful AI assistant. Provide clear, accurate, and comprehensive answers."
            },
            {
                "role": "user",
                "content": query
            }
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

Be critical but constructive. A score of 95 or above means the response is excellent and needs no further changes. Focus on what's missing or could be better."""

        messages = [
            {
                "role": "system",
                "content": "You are an expert critic who evaluates responses objectively. You must return only a single, valid JSON object and nothing else."
            },
            {
                "role": "user",
                "content": critique_prompt
            }
        ]
        
        critique_response_str = await self.call_llm(messages, temperature=0.3)
        
        try:
            # Clean the response to extract JSON
            if "```json" in critique_response_str:
                json_part = critique_response_str.split("```json")[1].split("```")[0].strip()
            else:
                json_part = critique_response_str.strip()
            
            critique = json.loads(json_part)
            return critique
        except (json.JSONDecodeError, IndexError) as e:
            print(f"❌ Failed to parse critique JSON: {e}")
            print(f"Raw critique response: {critique_response_str}")
            # Return a fallback critique when parsing fails
            return {
                "overall_score": 75, "strengths": ["Basic response provided"], "weaknesses": ["Could be more detailed"], 
                "specific_improvements": ["Add more specific information"], "is_satisfactory": False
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
            {
                "role": "system",
                "content": "You are an expert assistant who excels at refining and improving text based on constructive feedback."
            },
            {
                "role": "user",
                "content": improvement_prompt
            }
        ]
        
        print("🔧 Generating improved response...")
        improved = await self.call_llm(messages, temperature=0.7)
        print(f"✅ Improved response generated ({len(improved)} chars)")
        return improved
    
    async def self_improve(self, query: str) -> Dict[str, Any]:
        """Main self-improvement loop (Corrected Logic)"""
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

            # Use a stricter score (e.g., 95) to encourage actual improvement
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
        """Interactive chat interface with self-improvement"""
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
    """Main function to run the self-improving agent"""
    # Hardcoded API key as requested
    api_key = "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"
    
    # Initialize agent with valid API key
    agent = SelfImprovingAgent(api_key)
    
    print("\n" + "="*60)
    print("🚀 SELF-IMPROVING AI AGENT")
    print("="*60)
    print("💡 This agent critiques and improves its own responses!")
    print("� You'll see the full improvement journey for each query")
    print("💬 Type 'quit' or 'exit' to stop\n")
    print("="*60 + "\n")
    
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