#!/bin/sh
# Tải UCR Time Series Archive 2018 và giải nén các bộ dùng trong phần chuỗi thời gian.
#   scripts/fetch_ucr.sh [thư_mục_đích] [tên_bộ ...]     (mặc định: data/ucr, 4 bộ của benchmark)
#
# Nguồn: https://www.cs.ucr.edu/~eamonn/time_series_data_2018/ (file zip khoảng 300 MB).
# Mật khẩu zip là phần còn thiếu của một câu trong Introduction của bài báo mô tả archive
# (arXiv 1810.07758); tài liệu của UCR yêu cầu người dùng tự đọc để biết.
# Khi dùng dữ liệu này, hãy trích dẫn: Dau et al., "The UCR Time Series Classification Archive", 2018.
set -eu

DEST=${1:-data/ucr}
[ $# -gt 0 ] && shift
if [ $# -gt 0 ]; then SETS="$*"; else SETS="ItalyPowerDemand ECG200 GunPoint Yoga"; fi

URL="https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCRArchive_2018.zip"
ZIP="$DEST/_download/UCRArchive_2018.zip"
PASSWORD="someone"

mkdir -p "$DEST/_download" "$DEST/raw"
if [ ! -f "$ZIP" ]; then
    echo "Đang tải $URL ..."
    curl -fSL -o "$ZIP" "$URL"
fi
for name in $SETS; do
    unzip -q -o -P "$PASSWORD" "$ZIP" "UCRArchive_2018/$name/*" -d "$DEST/raw"
    echo "Đã giải nén $name"
done
echo "Xong. Dữ liệu ở $DEST/raw/UCRArchive_2018/"
