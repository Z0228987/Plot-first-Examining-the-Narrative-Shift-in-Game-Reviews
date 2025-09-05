from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
import time

# Step 1: 配置无头浏览器（不弹出浏览器窗口）
options = Options()
options.headless = True  # 设为 False 会打开浏览器窗口，便于调试

# Step 2: 创建驱动（确保你本地装了 ChromeDriver，版本和Chrome浏览器匹配）
driver = webdriver.Chrome(options=options)

try:
    url = "https://archive.org/stream/Computer_Gaming_World_Issue_1.1/Computer_Gaming_World_Issue_1.1_djvu.txt"
    driver.get(url)

    # Step 3: 等待页面加载完成（视情况调整秒数）
    time.sleep(5)

    # Step 4: 抓取全文内容，看看页面源代码里哪里是主要文本，通常body即可
    body = driver.find_element(By.TAG_NAME, "body")
    full_text = body.text

    # Step 5: 保存到文件
    with open("full_text_selenium.txt", "w", encoding="utf-8") as f:
        f.write(full_text)

    print("全文内容已保存到 full_text_selenium.txt")

finally:
    driver.quit()
