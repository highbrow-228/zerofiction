# Third-party imports
from langfuse import Langfuse

# Local imports
from common.config.langfuse import langfuse_settings


def main() -> None:
    langfuse = Langfuse(**langfuse_settings.model_dump())

    # Sending a trace only logs errors
    # this call fails loudly on a wrong key or address
    langfuse.auth_check()

    with langfuse.start_as_current_observation(
        name="smoke-trace", input="ping"
    ) as span:
        span.update(output="pong")
        url = langfuse.get_trace_url()

    langfuse.flush()
    print(url)


if __name__ == "__main__":
    main()
