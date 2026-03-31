import httpx
from bs4 import BeautifulSoup
import re


async def fetch_url_content(url: str) -> str:
    """Fetch a URL and extract the main text content from it."""
    # TODO: validate that url is actually a valid url
    # TODO: handle pdfs and other file types
    async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
        response = await client.get(url)
        response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # remove script and style tags
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)

    # basic cleanup
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned = "\n".join(lines)
    return cleaned
