import requests
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from tqdm import tqdm
import os
import time

# 构造两种可能的URL形式
def build_candidate_urls(version):
    identifier = f"Computer_Gaming_World_Issue_{version}"
    base_url = f"https://archive.org/stream/{identifier}/"
    return [
        (base_url + f"cgw_{version}_djvu.txt", identifier),
        (base_url + f"{identifier}_djvu.txt", identifier)
    ]

# 使用Selenium抓取网页中的动态加载文本
def fetch_txt_with_selenium(url, driver):
    driver.get(url)
    time.sleep(4)
    body = driver.find_element(By.TAG_NAME, "body")
    return body.text

def main():
    # 构造version列表
    volumes = []

    # 老版本格式：1.0 到 5.9
    for i in range(1, 6):
        for j in range(0, 10):
            volumes.append(f"{i}.{j}")

    # 新版本格式：25 到 268
    for k in range(25, 269):
        volumes.append(str(k))

    # 输出目录
    output_dir = "cgw_txt_crawled"
    os.makedirs(output_dir, exist_ok=True)

    # 设置 Selenium（无头模式）
    options = Options()
    options.headless = True
    driver = webdriver.Chrome(options=options)

    try:
        for version in tqdm(volumes, desc="扫描中"):
            candidates = build_candidate_urls(version)
            for url, identifier in candidates:
                resp = requests.head(url)
                if resp.status_code == 200:
                    try:
                        text = fetch_txt_with_selenium(url, driver)
                        with open(os.path.join(output_dir, f"{identifier}.txt"), "w", encoding="utf-8") as f:
                            f.write(text)
                        tqdm.write(f"✔ 成功下载：{identifier}")
                    except Exception as e:
                        tqdm.write(f"⚠ 读取失败：{identifier} - {str(e)}")
                    break  # 一旦成功一个链接就停止尝试该版本
    finally:
        driver.quit()

if __name__ == "__main__":
    main()


