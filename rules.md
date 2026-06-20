# CÁC QUY TẮC VIẾT ĐỒ ÁN TỐT NGHIỆP (HUST)

## 1. Quy cách định dạng chung
* **Khổ giấy**: A4, in hai mặt (`twoside`).
* **Font chữ**: Times New Roman, cỡ **13pt**.
* **Căn lề (Margins)**:
  * Lề trên (Top): `2.0 cm`
  * Lề dưới (Bottom): `2.0 cm`
  * Lề trái (Left): `3.5 cm` (cho việc đóng gáy)
  * Lề phải (Right): `2.5 cm`
* **Giãn dòng**: `1.5` (sử dụng lệnh `\onehalfspacing`).
* **Khoảng cách đoạn**: `6pt` (`\parskip`).
* **Thụt lề đầu dòng**: `15pt` (`\parindent`).
* **Đóng quyển**: Bìa trước và bìa sau liền khổ, đóng gáy bằng **keo nhiệt** (không bấm ghim hay dùng băng dính). Chữ trên gáy: `Kỳ làm ĐATN - NGÀNH - HỌ TÊN - MSSV`.

## 2. Văn phong và cách viết
* **Văn phong khoa học**: 
  * Khách quan, ngắn gọn, súc tích.
  * Tuyệt đối không dùng từ văn nói, từ ngữ phóng đại, cảm xúc (như *tuyệt vời, cực kỳ hữu ích, cực hay...*).
  * Viết đầy đủ chủ ngữ, vị ngữ.
* **Hạn chế gạch đầu dòng**: 
  * ĐATN là báo cáo học thuật, không phải slide. Viết thành các đoạn văn phân tích đầy đủ.
  * Khi liệt kê, ưu tiên dùng ký tự La Mã viết thường trong ngoặc đơn: `(i) ...`, `(ii) ...`, `(iii) ...`.
* **Không đạo văn**: Trích dẫn nguồn đầy đủ theo chuẩn **IEEE** cho mọi nội dung không tự viết/vẽ ra.

## 3. Quy tắc hình vẽ, bảng biểu và công thức
* **Tham chiếu bắt buộc**: Tất cả hình vẽ, bảng biểu, công thức phải được giải thích và tham chiếu tới ít nhất một lần trong văn bản (sử dụng `\ref`, `\eqref`). Không tự ý chèn mà không mô tả.
* **Vị trí chú thích**: 
  * Đối với hình ảnh: Chú thích (`caption`) đặt **dưới** hình.
  * Đối với bảng biểu: Chú thích (`caption`) đặt **trên** bảng.
* **Đánh số**: Hình ảnh và bảng biểu được đánh số theo chương (Ví dụ: `Hình 1.1`, `Hình 1.2`, `Bảng 2.1`...).

## 4. Tài liệu tham khảo
* Sử dụng chuẩn trích dẫn **IEEE** (`\cite`).
* Không lấy slide bài giảng, Wikipedia hoặc trang web không chính thống làm tài liệu tham khảo.
* Chỉ tài liệu được trích dẫn mới xuất hiện trong danh mục tài liệu tham khảo.

## 5. Quy tắc cấu trúc chương
* Mỗi chương phải có phần **Tổng quan chương** ở đầu và phần **Kết chương** ở cuối để liên kết mạch lạc giữa các chương.
* Phân chia chương tối ưu cho đề tài ứng dụng:
  * **Chương 1**: Giới thiệu đề tài (Đặt vấn đề, Mục tiêu, Giải pháp sơ bộ, Bố cục).
  * **Chương 2**: Khảo sát hiện trạng, biểu đồ Use Case tổng quan/phân rã, đặc tả Use Case chính (4-7 cái), yêu cầu phi chức năng.
  * **Chương 3**: Nền tảng lý thuyết và công nghệ (phải giải thích lý do lựa chọn so với các phương án thay thế).
  * **Chương 4**: Phân tích thiết kế, cài đặt thử nghiệm (Kiến trúc, UML package, Sequence, ERD, thống kê code, kết quả kiểm thử, mô hình triển khai).
  * **Chương 5**: Các giải pháp và đóng góp nổi bật (tối thiểu 5 trang, phần cốt lõi để chấm điểm).
  * **Chương 6**: Kết luận và hướng phát triển.

* **Quy tắc viết Bố cục đồ án (ở cuối Chương 1)**:
  * Sinh viên cần viết mô tả thành đoạn văn đầy đủ về nội dung từng chương còn lại. Tuyệt đối không viết ý hay gạch đầu dòng. Chương 1 không cần mô tả lại trong phần này.
  * *Ví dụ tham khảo mô tả chương:* "Chương *** trình bày đóng góp chính của đồ án, đó là một nền tảng ABC cho phép khai phá và tích hợp nhiều nguồn dữ liệu, trong đó mỗi nguồn dữ liệu lại có định dạng đặc thù riêng. Nền tảng ABC được phát triển dựa trên khái niệm DEF, là các module ngữ nghĩa trợ giúp người dùng tìm kiếm, tích hợp và hiển thị trực quan dữ liệu theo mô hình cộng tác và mô hình phân tán."

* **Quy tắc viết Tổng quan chương và Kết chương**:
  * Mỗi chương của đồ án (trừ các phần bìa, mục lục) trong phần nội dung chính nên có phần **Tổng quan** ở đầu chương và **Kết chương** ở cuối chương.
  * Hai phần này đều có định dạng văn bản bình thường (`Normal`), không tạo định dạng riêng biệt (không in đậm/in nghiêng toàn bộ, không đóng khung, v.v.).
  * **Tổng quan chương**:
    * Sinh viên nên có sự liên kết với chương trước (chương N-1), trình bày sơ bộ lý do xuất hiện và sự cần thiết của chương hiện tại (chương N) trong đồ án. Sau đó, giới thiệu các vấn đề và các đề mục lớn sẽ được trình bày trong chương.
    * *Ví dụ:* "Chương 3 đã thảo luận về nguồn gốc ra đời, cơ sở lý thuyết và các nhiệm vụ chính của bài toán tích hợp dữ liệu. Chương 4 này sẽ trình bày chi tiết các công cụ tích hợp dữ liệu theo hướng tiếp cận “mashup”. Với mục đích và phạm vi của đề tài, sáu nhóm công cụ tích hợp dữ liệu chính được trình bày bao gồm: (i) nhóm công cụ ABC trong phần 4.1, (ii) nhóm công cụ DEF trong phần 4.2, nhóm công cụ GHK trong phần 4.3, v.v."
  * **Kết chương**:
    * Sinh viên đưa ra một số kết luận quan trọng của chương. Những vấn đề được mở ra trong phần Tổng quan cần được tóm tắt lại nội dung và cách giải quyết/thực hiện.
    * Sinh viên lưu ý không viết Kết chương giống hệt phần Tổng quan. Sau khi đọc Kết chương, người đọc cần nắm được sơ bộ nội dung và giải pháp đã thực hiện trong chương.
    * Nên có thêm một câu cuối để liên kết dẫn dắt tới chương tiếp theo.
    * *Ví dụ:* "Chương này đã phân tích chi tiết sáu nhóm công cụ tích hợp dữ liệu. Nhóm công cụ ABC và DEF thích hợp với những bài toán tích hợp dữ liệu phạm vi nhỏ. Trong khi đó, nhóm công cụ GHK lại chứng tỏ thế mạnh của mình với những bài toán cần độ chính xác cao, v.v. Từ kết quả nghiên cứu và phân tích về sáu nhóm công cụ tích hợp dữ liệu này, tôi đã thực hiện phát triển phần mềm tự động bóc tách và tích hợp dữ liệu sử dụng nhóm công cụ GHK. Phần này được trình bày trong chương tiếp theo – Chương 5."

## 6. Hướng dẫn soạn thảo LaTeX và Quy định bổ sung từ mẫu báo cáo

### 6.1. Quy định chung bổ sung
* **Thống nhất toàn báo cáo**: Đảm bảo đồng bộ về font chữ, căn dòng hai bên, hình ảnh, bảng biểu, margin trang, đánh số trang bằng cách sử dụng đúng mẫu template. Khi copy-paste từ tài liệu khác, chọn chế độ "Text Only" (dán dưới dạng văn bản thuần) để không làm vỡ định dạng của template.
* **Nghiêm cấm đạo văn**: Trích dẫn nguồn đầy đủ theo chuẩn IEEE cho tất cả nội dung không tự viết/vẽ (câu trích dẫn, hình ảnh, bảng biểu, v.v.). Phát hiện đạo văn sẽ bị cấm bảo vệ đồ án.
* **Tham chiếu bắt buộc**: Tất cả hình vẽ, bảng biểu, công thức, tài liệu tham khảo phải được giải thích và tham chiếu đến ít nhất một lần trong văn bản. Không đưa hình vẽ/bảng biểu vào một cách tùy hứng mà không có mô tả đi kèm.
* **Hạn chế gạch đầu dòng**: Viết thành các đoạn văn diễn giải đầy đủ, rõ ràng và đúng ngữ pháp. Khi cần liệt kê, ưu tiên sử dụng phong cách khoa học với ký tự La Mã đặt trong ngoặc đơn: `(i) ...`, `(ii) ...`, `(iii) ...`.
* **Sử dụng danh sách (bullet)**: Nếu bắt buộc phải dùng danh sách liệt kê, cần thống nhất ký hiệu danh sách (style bullet) cho toàn bộ các cấp trong báo cáo (ví dụ: dùng hình tròn đen cho cấp 1).
  * *Mẫu mã nguồn LaTeX cho danh sách:*
    ```latex
    \begin{itemize}
    \item Đây là mục 1 – Thực sự không còn cách nào khác tôi mới dùng đến việc bullet trong báo cáo.
    \item Đây là mục 2 – Nghĩ lại thì tôi có thể không cần dùng bullet cũng được.
    \end{itemize}
    ```

### 6.2. Quy định ghi Ngành học
Sinh viên phải ghi chính xác tên Ngành hoặc Chuyên ngành trên bìa và gáy đồ án (nếu có chuyên ngành thì không cần ghi chuyên ngành):
* **Hệ Kỹ sư chính quy**:
  * Từ khóa K61 trở về trước: *Ngành Kỹ thuật phần mềm*
  * Từ khóa K62 trở về sau: *Ngành Khoa học máy tính*
* **Hệ Cử nhân**: *Ngành Công nghệ thông tin*
* **Chương trình EliteTech**:
  * Chương trình Việt Nhật / Kỹ sư tài năng (KSTN): *Ngành Công nghệ thông tin*
  * Chương trình ICT Global: *Ngành Information Technology*
  * Chương trình DS&AI: *Ngành Khoa học dữ liệu*

### 6.3. Môi trường liệt kê trong LaTeX (Đánh dấu và Đánh số)
LaTeX cung cấp hai môi trường liệt kê cơ bản không yêu cầu thêm gói bổ sung:
* **Đánh dấu (không thứ tự - `itemize`)**:
  ```latex
  \begin{itemize}
    \item Nội dung thứ nhất được viết ở đây.
    \item Nội dung thứ hai được viết ở đây.
  \end{itemize}
  ```
* **Đánh số (có thứ tự - `enumerate`)**:
  ```latex
  \begin{enumerate}
    \item Nội dung thứ nhất được viết ở đây.
    \item Nội dung thứ hai được viết ở đây.
  \end{enumerate}
  ```

### 6.4. Cách thêm Bảng biểu (`table`)
Tất cả các bảng biểu phải được đề cập đến trong phần nội dung văn bản, đồng thời phải được phân tích và bình luận. Chú thích của bảng biểu được đặt ở **phía trên** bảng.
* *Mẫu mã nguồn tạo bảng:*
  ```latex
  \begin{table}[h!]
  \centering
  \begin{tabular}{||c c c c||} 
   \hline
   Col1 & Col2 & Col2 & Col3 \\ [0.5ex] 
   \hline\hline
   1 & 6 & 87837 & 787 \\ 
   2 & 7 & 78 & 5415 \\
   3 & 545 & 778 & 7507 \\
   4 & 545 & 18744 & 7560 \\
   5 & 88 & 788 & 6344 \\ [1ex] 
   \hline
  \end{tabular}
  \caption{Table to test captions and labels.}
  \label{table:1}
  \end{table}
  ```
* *Lưu ý*: Có thể sử dụng công cụ [Tables Generator](https://www.tablesgenerator.com/) để hỗ trợ sinh mã bảng LaTeX, và tham khảo thêm tại [Overleaf Tables Guide](https://www.overleaf.com/learn/latex/Tables).

### 6.5. Cách chèn Hình ảnh (`figure`)
Tất cả các hình vẽ phải được đề cập đến trong phần nội dung, phân tích và bình luận. Tiêu đề chú thích của hình vẽ được đặt ở **phía dưới** hình.
* *Mẫu mã nguồn chèn hình:*
  ```latex
  \begin{figure}
  \centering
  \includegraphics[width=0.75\linewidth]{Hinhve/IoT.png}
  \caption{Internet vạn vật}
  \label{fig:iot}
  \end{figure}
  ```
* *Lưu ý*: Tham khảo thêm tại [Overleaf Images Guide](https://www.overleaf.com/learn/latex/Inserting_Images).

### 6.6. Trích dẫn tài liệu tham khảo
* Áp dụng cách liệt kê và trích dẫn theo quy định của IEEE bằng lệnh `\cite{key}`. Ví dụ: `\cite{scott2013sdn}`, `\cite{ashton2009internet}`.
* Chỉ các tài liệu thực sự được trích dẫn trong nội dung mới xuất hiện trong danh mục tài liệu tham khảo cuối đồ án.
* Tài liệu tham khảo phải từ các nguồn uy tín, chính thống (sách, bài báo tạp chí, hội nghị khoa học), hạn chế lấy từ wikipedia hoặc các website không rõ nguồn gốc.

### 6.7. Cách viết phương trình và công thức toán học
Các gói hỗ trợ công thức (`amsmath`, `amssymb`, `amsfonts`) đã được tích hợp sẵn.
* **Phương trình có đánh số** (để tham chiếu qua `\ref` hoặc `\eqref`):
  ```latex
  \begin{equation}\label{pt31}
      F(x) = \int^a_b \frac{1}{3}x^3
  \end{equation}
  ```
* **Phương trình không đánh số** (sử dụng dấu sao `*`):
  ```latex
  \begin{equation*}\label{pt32}
      x[t_n] = \frac{1}{\sqrt{N}} \sum_{k=0}^{N-1}X[f_k]e^{j 2\pi n k/N}
  \end{equation*}
  ```

### 6.8. Quy cách đóng quyển đồ án
* Bìa trước chế bản theo quy định; bìa trước và bìa sau là giấy liền khổ.
* Sử dụng **keo nhiệt** để dán gáy khi đóng quyển (không dùng băng dính và dập ghim).
* Phần gáy đồ án cần ghi các thông tin tóm tắt theo định dạng: `Kỳ làm ĐATN - Ngành đào tạo - Họ và tên sinh viên - Mã số sinh viên`.
  * *Ví dụ:* `2022.1 - KỸ THUẬT MÁY TÍNH - NGUYỄN VĂN A - 20221234`

