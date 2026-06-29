from openai import OpenAI

def main():
    client = OpenAI(
        base_url="http://localhost:8095/v1",
        api_key="not-needed"
    )

    model_path = r"C:\Users\Public\Desktop\Agents\Gemma4-31B"

    query = input("Enter your query: ").strip()
    print("Sending request to local Gemma 4 reasoning model...\n")

    try:
        stream = client.chat.completions.create(
            model=model_path,
            messages=[
                {"role": "user", "content": query}
            ],
            temperature=0.7,
            max_tokens=512,
            stream=True
        )

        print("--- Thinking ---")
        thinking = True
        
        for chunk in stream:
            delta = chunk.choices[0].delta
            
            # Print the reasoning/thinking tokens
            if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                print(delta.reasoning_content, end="", flush=True)
                
            # Transition to the final answer tokens
            elif delta.content:
                if thinking:
                    print("\n\n--- Final Response ---")
                    thinking = False
                print(delta.content, end="", flush=True)
                
        print("\n----------------------")

    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()