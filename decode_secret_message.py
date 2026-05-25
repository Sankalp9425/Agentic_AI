"""
Decode a Secret Message from a Google Doc

Fetches a published Google Doc containing a table of Unicode characters with
their (x, y) grid positions, reconstructs the 2D grid, and prints it.
When viewed in a fixed-width font the grid displays uppercase letters.

How it works:
1. The function fetches the HTML of the published Google Doc and parses the
   table using BeautifulSoup. Each row (after the header) contains an
   x-coordinate, a Unicode character, and a y-coordinate.
2. It determines the grid dimensions from the maximum x and y values, builds
   a 2D list filled with spaces, and places each character at its (x, y)
   position — where y=0 is the top row and x=0 is the leftmost column.
3. Finally it prints every row of the grid (with trailing spaces stripped),
   rendering the secret message as block-character letters.
"""

import requests
from bs4 import BeautifulSoup


def decode_secret_message(url: str) -> None:
    """Fetch a Google Doc grid spec and print the decoded character grid."""
    response = requests.get(url)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    table = soup.find("table")
    rows = table.find_all("tr")

    grid_data = []
    for row in rows[1:]:  # skip header
        cells = [c.get_text(strip=True) for c in row.find_all("td")]
        x = int(cells[0])
        char = cells[1]
        y = int(cells[2])
        grid_data.append((x, y, char))

    if not grid_data:
        return

    max_x = max(x for x, y, _ in grid_data)
    max_y = max(y for _, y, _ in grid_data)

    grid = [[" "] * (max_x + 1) for _ in range(max_y + 1)]
    for x, y, char in grid_data:
        grid[y][x] = char

    for row in grid:
        print("".join(row).rstrip())


if __name__ == "__main__":
    decode_secret_message(
        "https://docs.google.com/document/d/e/2PACX-1vSvM5gDlNvt7npYHhp_XfsJvuntUhq184By5xO_pA4b_gCWeXb6dM6ZxwN8rE6S4ghUsCj2VKR21oEP/pub"
    )
