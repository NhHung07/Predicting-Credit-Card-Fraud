# Biên dịch báo cáo FJCAI 2027

Thư mục này chứa toàn bộ nguồn cần thiết để biên dịch báo cáo, gồm main.tex, IEEEtran.cls của mẫu giảng viên, tám phần nội dung, tám hình PDF vector và hai bảng được xuất từ kết quả đã kiểm tra. Không cần dữ liệu cuộc thi, model, Python hoặc các thư mục khác của repo.

## Overleaf

Tải toàn bộ nội dung thư mục này lên một project Overleaf, chọn **XeLaTeX** làm Compiler và **main.tex** làm Main document, sau đó Recompile. Mặc định dùng TeX Gyre Termes, font serif có hỗ trợ tiếng Việt và có trong TeX Live. Không dùng pdfLaTeX vì nguồn dùng fontspec và Unicode.

## Windows

Cài Tectonic hoặc TeX Live có XeLaTeX. Mở PowerShell tại thư mục này và chạy:

```powershell
./build.ps1
```

Script dùng Times New Roman từ Windows nếu có, sao chép vào thư mục fonts chỉ trên máy local, rồi tạo `.build/main.pdf`. Bản PDF tham chiếu ở `../No_Mercy_FJCAI2027.pdf` được dựng với Times New Roman. Font Windows không được đưa vào Git. Nếu dùng TeX Gyre Termes, cách ngắt dòng có thể khác nhẹ.

## Linux, macOS hoặc lệnh trực tiếp

Với XeLaTeX, chạy hai lần từ thư mục này:

```sh
mkdir -p .build
xelatex -interaction=nonstopmode -halt-on-error -output-directory=.build main.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory=.build main.tex
```

Hoặc dùng Tectonic:

```sh
mkdir -p .build
tectonic -X compile main.tex --outdir .build --keep-logs
```

Đường dẫn hình và section là tương đối. Trích dẫn được khai báo trong phần cuối, không cần chạy BibTeX. Lần đầu Tectonic có thể cần mạng để tải gói và font. Trình biên dịch giữ nội dung tiếng Việt và header kết thúc bằng “- phòng 208”.

## Chỉnh sửa

Sửa nội dung trong sections, hình trong figures, các bảng bổ sung trong tables. Main document dùng cùng thông số A4, 9 pt và hai cột của mẫu FJCAI. Dữ liệu lịch sử, tái lập và đối chứng mới được ghi nguồn riêng trong bài. Hai bài Selected gốc chưa có đầy đủ artifact để đối chiếu, và phép kiểm định meta dùng thư viện OOF cố định.
