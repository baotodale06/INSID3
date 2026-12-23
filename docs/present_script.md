# Kịch bản thuyết trình đồ án CS331

**Đề tài**

Khảo sát và cải tiến biểu diễn đặc trưng trong phân vùng ảnh theo ngữ cảnh với DINOv3

Kịch bản theo thứ tự 23 slide của [INSID3_Project_Presentation.pptx](INSID3_Project_Presentation.pptx). Số liệu thực nghiệm sử dụng [GL_INSID3_Full_Results_Report.md](GL_INSID3_Full_Results_Report.md). Cách xưng hô trong kịch bản là “nhóm em”.

## Slide 1. Giới thiệu đề tài

Kính chào thầy cô và các bạn. Hôm nay, nhóm em xin trình bày đồ án môn Thị giác máy tính nâng cao với đề tài “Khảo sát và cải tiến biểu diễn đặc trưng trong phân vùng ảnh theo ngữ cảnh với DINOv3”.

Đề tài tập trung nghiên cứu cách biểu diễn đối tượng trong INSID3, một phương pháp phân vùng ảnh sử dụng đặc trưng từ DINOv3 mà không cần huấn luyện thêm. Cụ thể, nhóm em khảo sát việc thay thế một vector đại diện toàn cục bằng nhiều vector đại diện cục bộ và đề xuất cách kết hợp hai dạng biểu diễn này.

## Slide 2. Cấu trúc trình bày

Bài trình bày gồm bảy phần. Đầu tiên, nhóm em sẽ giới thiệu bài toán, mục tiêu nghiên cứu và các công trình liên quan. Tiếp theo, nhóm em trình bày phương pháp INSID3 gốc và hai biến thể được triển khai là MP-INSID3 và GL-INSID3.

Sau đó là phần thiết lập thực nghiệm, kết quả trên COCO và PASCAL-Part, cùng với phân tích những trường hợp phương pháp cải tiến hoạt động tốt hoặc gặp thất bại. Cuối cùng, nhóm em sẽ tổng kết những gì đã đạt được và các hướng phát triển tiếp theo.

## Slide 3. Bối cảnh và vấn đề nghiên cứu

Phân vùng ảnh là bài toán xác định những pixel thuộc đối tượng hoặc vùng quan tâm trong một bức ảnh. Với các phương pháp học có giám sát, việc mở rộng sang lớp đối tượng mới thường đòi hỏi dữ liệu gán nhãn và quá trình huấn luyện.

In-context segmentation tiếp cận bài toán bằng cách cung cấp một ảnh ví dụ đã có mặt nạ, từ đó phân vùng đối tượng cùng ngữ nghĩa trong một ảnh mới. Ví dụ, nếu ảnh tham chiếu có mặt nạ đánh dấu một con chó, mô hình cần tìm vùng con chó trong ảnh truy vấn dù tư thế, màu sắc hoặc bối cảnh đã thay đổi.

INSID3 thực hiện việc này thông qua các đặc trưng không gian của DINOv3 đã được huấn luyện trước. Điều này cho phép nhóm em nghiên cứu trực tiếp cách đối sánh và biểu diễn đối tượng mà vẫn giữ cố định trọng số mô hình nền.

## Slide 4. Phát biểu bài toán one-shot

Trong đề tài này, nhóm em xem xét thiết lập one-shot, tức là mỗi lần suy luận chỉ có một ảnh tham chiếu.

Đầu vào gồm ảnh tham chiếu, mặt nạ nhị phân xác định foreground của ảnh tham chiếu, và một ảnh truy vấn khác. Foreground là vùng đối tượng hoặc bộ phận mà chúng ta muốn tìm trong ảnh truy vấn.

Hai ảnh được đưa qua DINOv3 để trích xuất đặc trưng. Dựa vào mặt nạ tham chiếu, phương pháp xác định đặc trưng của vùng quan tâm, đối sánh với đặc trưng của ảnh truy vấn, sau đó hợp nhất các vùng phù hợp thành mặt nạ nhị phân dự đoán.

Mặt nạ thực của ảnh truy vấn chỉ được sử dụng để tính các chỉ số đánh giá sau khi suy luận.

## Slide 5. Mục tiêu nghiên cứu

Trong INSID3 gốc, tất cả patch foreground trên ảnh tham chiếu được tổng hợp thành một prototype toàn cục. Tuy nhiên, một đối tượng có thể chứa nhiều vùng mang đặc trưng khác nhau. Ví dụ, đối tượng người gồm tóc, da và trang phục. Khi lấy trung bình toàn bộ đặc trưng, thông tin của những vùng nhỏ có thể bị suy giảm.

Xuất phát từ quan sát này, mục tiêu đầu tiên của nhóm em là tái lập INSID3 gốc để làm baseline. Sau đó, nhóm em triển khai MP-INSID3 với nhiều prototype cục bộ, rồi thiết kế GL-INSID3 kết hợp thông tin toàn cục và cục bộ.

Mục tiêu thực nghiệm là đánh giá liệu những thay đổi này có giúp cải thiện khả năng phân vùng trên ảnh truy vấn hay không. Ngoài COCO, nhóm em đã mở rộng đánh giá sang PASCAL-Part để khảo sát thêm phân vùng ở cấp bộ phận.

## Slide 6. Nghiên cứu liên quan và khoảng trống

Đề tài dựa trên bốn công trình chính.

DINOv3 cung cấp các vector đặc trưng theo từng patch ảnh, cho phép đối sánh nội dung thị giác giữa các ảnh. INSID3 tận dụng những đặc trưng này để thực hiện in-context segmentation bằng prototype toàn cục trong thiết lập không cần huấn luyện thêm.

Hai công trình Prototype Mixture Models và Adaptive Prototype Learning and Allocation nghiên cứu cách sử dụng nhiều prototype hoặc phân bổ prototype thích nghi trong few-shot segmentation. Những công trình này gợi ý rằng nhiều vector đại diện có thể biểu diễn tốt hơn sự đa dạng của foreground.

Từ đó, nhóm em đặt vấn đề áp dụng cách biểu diễn đa prototype vào pipeline INSID3, đồng thời giữ nguyên thiết lập training-free để khảo sát riêng ảnh hưởng của phương pháp biểu diễn.

## Slide 7. Câu hỏi nghiên cứu

Nhóm em đặt ra bốn câu hỏi nghiên cứu.

Câu hỏi thứ nhất là khi tăng số lượng prototype, chất lượng biểu diễn foreground trên ảnh tham chiếu thay đổi như thế nào.

Câu hỏi thứ hai là liệu biểu diễn chi tiết hơn có giúp tăng mIoU trên ảnh truy vấn hay không. Đây là một câu hỏi riêng vì đặc trưng phù hợp với một ảnh cụ thể chưa chắc sẽ chuyển giao tốt sang ảnh khác.

Câu hỏi thứ ba liên quan đến hai cải tiến của GL-INSID3. Nhóm em muốn đo mức độ phục hồi mIoU khi lọc các cụm nhỏ và kết hợp thông tin toàn cục.

Cuối cùng, nhóm em xem xét kết quả thực nghiệm có đủ bằng chứng để khẳng định GL-INSID3 vượt INSID3 gốc hay chưa. Phần kết quả sẽ lần lượt trả lời những câu hỏi này.

## Slide 8. INSID3 – Trích xuất và hiệu chỉnh đặc trưng

Trước khi trình bày hai biến thể cải tiến, nhóm em xin giải thích pipeline của INSID3 gốc.

Với ảnh đầu vào kích thước 512 nhân 512, DINOv3-L/16 tạo ra một lưới 32 nhân 32 patch, mỗi patch được biểu diễn bằng một vector có 1.024 chiều.

Các vector này chứa cả thông tin nội dung thị giác và thành phần liên quan đến vị trí patch. Để giảm ảnh hưởng của vị trí khi đối sánh giữa hai ảnh, INSID3 sử dụng đặc trưng của một ảnh đen và phân rã SVD để ước lượng không gian con vị trí, với rank bằng 500 trong thực nghiệm.

Trong công thức trên slide, phép nhân với ma trận I trừ U nhân U chuyển vị loại bỏ thành phần thuộc không gian con đó. Vector kết quả tiếp tục được chuẩn hóa L2 để sử dụng cosine similarity trong các bước đối sánh.

## Slide 9. INSID3 – Prototype và vùng ứng viên

Sau khi có đặc trưng đã hiệu chỉnh, mặt nạ tham chiếu được đưa về độ phân giải patch để xác định các patch foreground. INSID3 lấy trung bình đặc trưng của các patch này rồi chuẩn hóa để tạo prototype toàn cục, ký hiệu là p g.

Đầu tiên, ở bước đối sánh thuận, mỗi patch truy vấn được tính độ tương đồng cosine với prototype. Patch có điểm lớn hơn 0 được giữ lại. Nếu điều kiện này không chọn được patch nào, phương pháp dùng ngưỡng dự phòng tại phân vị 0,9.

Tiếp theo, đối sánh ngược tìm patch tương đồng nhất với patch truy vấn trong toàn bộ ảnh tham chiếu. Patch tìm được phải nằm trong vùng foreground đã gán nhãn.

Chỉ những patch truy vấn thỏa mãn cả hai điều kiện mới được đưa vào vùng ứng viên. Hai phép đối sánh giúp kiểm tra mức độ phù hợp của vùng truy vấn đối với đối tượng tham chiếu.

## Slide 10. INSID3 – Nhóm và hợp nhất vùng

Vùng ứng viên mới xác định những patch có khả năng thuộc đối tượng. Để tận dụng sự liên quan giữa các patch, INSID3 thực hiện phân cụm phân cấp bằng average linkage trên đặc trưng gốc của ảnh truy vấn.

Trong các cụm có chứa patch ứng viên, phương pháp chọn một cụm seed, tức là cụm hạt giống có độ tương đồng lớn nhất với prototype tham chiếu.

Điểm của một cụm được tính bằng tích của tỷ lệ patch ứng viên trong cụm, độ tương đồng của cụm với prototype tham chiếu và độ tương đồng giữa cụm đó với seed. Một cụm có điểm cao khi chứa nhiều patch ứng viên, phù hợp với đối tượng tham chiếu và có đặc trưng gần với seed.

Các cụm có điểm lớn hơn ngưỡng 0,2 được hợp nhất. Sau đó, phương pháp nội suy song tuyến tính và nhị phân hóa để tạo mặt nạ phân vùng cuối cùng.

## Slide 11. MP-INSID3 – Nhiều prototype cục bộ

Ở biến thể đầu tiên, nhóm em thay prototype duy nhất bằng tối đa K prototype cục bộ nhằm biểu diễn nhiều nhóm đặc trưng khác nhau trong foreground.

Nhóm em áp dụng spherical K-means trực tiếp trên tập đặc trưng foreground. Thuật toán gán patch vào centroid dựa trên cosine similarity, sau đó cập nhật centroid bằng trung bình đặc trưng đã chuẩn hóa. Điểm khởi tạo đầu tiên là patch gần trung bình nhất, các điểm tiếp theo được chọn xa những centroid đã có nhằm tăng sự đa dạng.

Số cụm khởi tạo còn được giới hạn bởi số lượng patch foreground, tránh yêu cầu quá nhiều prototype khi vùng tham chiếu nhỏ. Quá trình phân cụm chạy tối đa 20 vòng lặp.

Khi đối sánh một đặc trưng truy vấn, MP-INSID3 lấy điểm tương đồng lớn nhất trong số các prototype. Hàm điểm này được áp dụng ở bước đối sánh thuận, chọn seed và tính độ tương đồng cụm. Đối sánh ngược và cơ chế hợp nhất vùng được kế thừa từ INSID3.

## Slide 12. GL-INSID3 – Kết hợp toàn cục và cục bộ

Các thực nghiệm ban đầu cho thấy việc dùng nhiều prototype có thể làm giảm mIoU. Một nguyên nhân tiềm năng là prototype được tạo từ rất ít patch có thể chỉ mô tả một đặc điểm riêng của ảnh tham chiếu.

Vì vậy, GL-INSID3 bổ sung hai thay đổi. Thứ nhất, với tối đa bốn prototype cục bộ, phương pháp chỉ giữ những centroid có ít nhất bốn patch foreground hỗ trợ. Nếu không còn centroid đạt yêu cầu, prototype toàn cục được dùng làm dự phòng.

Thứ hai, nhóm em kết hợp hai điểm tương đồng bằng trọng số lambda. Thành phần đầu của công thức là cosine similarity với prototype toàn cục, còn thành phần thứ hai là cosine similarity lớn nhất với các prototype cục bộ đã lọc.

Khi lambda bằng 0,25, điểm toàn cục đóng góp 75% và điểm cục bộ đóng góp 25%. Mục đích của cách kết hợp này là duy trì thông tin ngữ nghĩa chung của đối tượng, đồng thời tận dụng đặc trưng cục bộ trong những vùng mà prototype toàn cục biểu diễn chưa tốt.

## Slide 13. Bộ dữ liệu và phạm vi thực nghiệm

Nhóm em đánh giá các phương pháp trên hai bộ dữ liệu với đầy đủ bốn fold.

Bộ thứ nhất là COCO, gồm 80 lớp đối tượng và tổng cộng 4.000 episode. Đây là bộ dữ liệu dùng để khảo sát khả năng phân vùng ở cấp đối tượng.

Bộ thứ hai là PASCAL-Part, gồm 56 lớp bộ phận với tổng cộng 8.459 episode. Bốn fold lần lượt tương ứng với động vật, đồ vật trong nhà, người và phương tiện. Ví dụ, thay vì phân vùng toàn bộ xe, bài toán có thể yêu cầu tìm riêng bánh xe.

Kết hợp hai bộ dữ liệu giúp đánh giá phương pháp ở hai mức ngữ nghĩa khác nhau. LVIS, với số lượng lớp lớn và phân bố tần suất không đồng đều, được xem là hướng mở rộng cho thực nghiệm sau này.

## Slide 14. Cấu hình và quy trình đánh giá

Để so sánh các phương pháp trong điều kiện có kiểm soát, nhóm em sử dụng cùng cấu hình thực nghiệm cho mọi lần chạy.

Cụ thể, ảnh đầu vào có kích thước 512 nhân 512, backbone là DINOv3-L/16, SVD rank bằng 500, ngưỡng phân cụm bằng 0,6 và ngưỡng hợp nhất bằng 0,2. Tất cả đều chạy ở thiết lập one-shot với seed 0 và tắt CRF.

Có sáu cấu hình được so sánh. B0 là INSID3 gốc. M4 là MP-INSID3 với tối đa bốn prototype. Các cấu hình G4-100, G4-075, G4-050 và G4-025 đều là GL-INSID3 với cơ chế lọc cụm nhỏ, tương ứng với trọng số local là 1, 0,75, 0,50 và 0,25.

G4-100 đặc biệt hữu ích để khảo sát riêng tác động của lọc cụm nhỏ so với M4, vì cả hai cấu hình đều sử dụng điểm tương đồng cục bộ. Khi giảm lambda trong các cấu hình G4, nhóm em có thể đánh giá thêm tác động của thông tin toàn cục.

## Slide 15. Độ đo đánh giá

Độ đo chính của đề tài là mIoU. IoU đo tỷ lệ phần giao trên phần hợp giữa mặt nạ dự đoán và mặt nạ thực. Với mỗi lớp, nhóm em cộng tổng intersection và union của các episode thuộc lớp đó trước khi tính IoU. Sau đó, nhóm em lấy trung bình IoU theo lớp trong từng fold và lấy trung bình bốn fold với trọng số bằng nhau.

Ngoài ra, precision cho biết trong số các pixel được mô hình dự đoán là foreground, có bao nhiêu pixel đúng. Recall cho biết tỷ lệ pixel foreground thực được mô hình tìm thấy. Hai chỉ số này được tính trên tổng TP, FP và FN của tất cả episode.

Nhóm em còn sử dụng sai số lượng tử hóa Q để đánh giá chất lượng prototype trên ảnh tham chiếu. Với từng patch foreground, ta lấy một trừ độ tương đồng với prototype cục bộ gần nhất rồi lấy trung bình. Q càng thấp thì tập prototype biểu diễn các patch tham chiếu càng sát. Việc đối chiếu Q với mIoU giúp xem xét sự khác biệt giữa chất lượng biểu diễn ảnh tham chiếu và khả năng khái quát sang ảnh truy vấn.

## Slide 16. So sánh B0, MP-INSID3 và GL-INSID3

Đây là bảng so sánh ba cấu hình đại diện trên cả hai bộ dữ liệu.

Trên COCO, baseline B0 đạt 54,27% mIoU. Khi chuyển sang M4, kết quả giảm còn 53,25%. GL-INSID3 với lambda bằng 0,25 đạt 54,21%, gần với kết quả của baseline.

Xu hướng này cũng xuất hiện trên PASCAL-Part. B0 đạt 48,27%, M4 giảm xuống 46,81%, còn G4-025 phục hồi lên 48,21%.

Quan sát thêm precision và recall, G4-025 đều cải thiện cả hai chỉ số so với M4 trên cả hai bộ dữ liệu. Trên COCO, recall của G4-025 còn cao hơn B0, từ 69,94% lên 70,09%, trong khi precision giảm nhẹ từ 75,05% xuống 74,73%. Điều này cho thấy phương pháp tìm được thêm một số pixel foreground nhưng đồng thời có thêm pixel bị phân đoạn nhầm.

Như vậy, việc dùng nhiều prototype đơn thuần chưa cải thiện được kết quả tổng thể. GL-INSID3 giúp giảm đáng kể mức suy giảm của M4, và nhóm em sẽ phân tích cụ thể tác động của từng cải tiến ở hai slide tiếp theo.

## Slide 17. Tác động của lọc cụm nhỏ

M4 làm giảm mIoU so với B0 lần lượt 1,02 điểm phần trăm trên COCO và 1,46 điểm phần trăm trên PASCAL-Part.

Sau khi lọc những cụm có dưới bốn patch, số prototype trung bình giảm từ 3,62 xuống 2,77 trên COCO, và từ 3,80 xuống 3,42 trên PASCAL-Part.

Đồng thời, sai số lượng tử hóa Q tăng trên cả hai bộ dữ liệu. Điều này có thể giải thích bởi việc một số prototype cục bộ bị loại bỏ, khiến tập prototype còn lại biểu diễn ít chi tiết hơn các đặc trưng foreground của ảnh tham chiếu.

Tuy vậy, G4-100 vẫn tăng mIoU so với M4 khoảng 0,37 điểm phần trăm trên COCO và 0,06 điểm phần trăm trên PASCAL-Part. Kết quả này gợi ý rằng việc biểu diễn quá sát một ảnh tham chiếu có thể làm phương pháp nhạy với những đặc trưng riêng của ảnh đó. Lọc cụm nhỏ có tiềm năng giúp các prototype khái quát tốt hơn sang ảnh truy vấn.

## Slide 18. mIoU của GL-INSID3 theo trọng số lambda

Sau khi lọc cụm nhỏ, nhóm em tiếp tục khảo sát mức đóng góp của thông tin toàn cục thông qua trọng số lambda.

Có thể thấy trong bảng, khi giảm lambda từ 1 xuống 0,25, mIoU của các biến thể GL-INSID3 tăng dần trên cả hai bộ dữ liệu. Mức tăng rõ rệt hơn trên PASCAL-Part, từ 46,87% ở G4-100 lên 48,21% ở G4-025. Điều này gợi ý rằng thông tin ngữ nghĩa toàn cục có vai trò quan trọng khi phân vùng các bộ phận của đối tượng.

Trong các biến thể cải tiến đã thử, G4-025 đạt kết quả tốt nhất. So với M4, mIoU tăng khoảng 0,97 điểm phần trăm trên COCO và 1,40 điểm phần trăm trên PASCAL-Part. Tính theo mức suy giảm ban đầu của M4 so với B0, cấu hình này phục hồi khoảng 94% và 96% trên hai bộ dữ liệu tương ứng.

Tuy nhiên, B0 vẫn dẫn đầu về mIoU trung bình bốn fold. Khoảng cách giữa G4-025 và baseline chỉ khoảng 0,06 điểm phần trăm trên mỗi bộ dữ liệu. Vì vậy, kết luận phù hợp ở đây là GL-INSID3 khắc phục phần lớn hạn chế của MP-INSID3, với kết quả tổng thể gần baseline.

## Slide 19. Các episode cải thiện rõ rệt

Để hiểu vì sao một số mẫu được cải thiện, nhóm em kiểm tra các chỉ số pixel và thông tin phân cụm trong log.

Trường hợp đầu tiên là COCO fold 2, episode 48. IoU tăng từ 29,61% ở B0 lên 92,84% ở G4-025. Số pixel foreground bị bỏ sót giảm từ hơn 45 nghìn xuống còn 1.767. Đây là một ví dụ về khả năng khôi phục foreground khi sử dụng biểu diễn đa prototype.

Trường hợp thứ hai là COCO fold 1, episode 435. M4 tìm được foreground nhưng tạo ra nhiều pixel false positive. Khi kết hợp thêm điểm toàn cục, G4-025 giảm số false positive từ 11.911 xuống 2.775 và đạt IoU 78,93%.

Trường hợp thứ ba là COCO fold 2, episode 579. M4 có một cụm chỉ gồm hai patch và đạt IoU bằng 0. Sau khi lọc cụm nhỏ, G4-100 đạt 87,82%. Đây là một trường hợp cho thấy lợi ích của việc lọc prototype ít patch hỗ trợ.

Cuối cùng, trên PASCAL-Part fold 2, episode 1077, ảnh tham chiếu chỉ có 30 patch foreground. Khi giảm lambda từ 1 xuống 0,25, IoU tăng từ 32,60% lên 77,18%, chủ yếu đi kèm với số pixel bị bỏ sót giảm.

Hiện tại nhóm em mới lưu metric và diagnostics trong log, nên những giải thích này dựa trên số liệu định lượng. Việc lưu ảnh và mặt nạ dự đoán sẽ giúp kiểm chứng trực quan các vùng được cải thiện.

## Slide 20. So sánh G4-025 với B0 theo lớp và episode

Ở slide này, nhóm em mở rộng phân tích từ các ví dụ riêng lẻ sang toàn bộ episode.

Trên COCO, G4-025 có 97 episode tăng IoU, 90 episode giảm và 3.813 episode có cùng giá trị IoU với B0, tương ứng 95,33%. Trên PASCAL-Part, có 296 episode tăng, 294 episode giảm và 7.869 episode có cùng giá trị IoU, tương ứng 93,02%.

Điều này cho thấy G4-025 giữ được giá trị IoU của baseline ở phần lớn các episode. Xét theo lớp, phương pháp cải thiện IoU ở 28 trên 80 lớp COCO và 25 trên 56 lớp PASCAL-Part.

Dù vậy, vẫn tồn tại những trường hợp thất bại rất nghiêm trọng. Chẳng hạn, PASCAL-Part fold 1, episode 359 có IoU 95,97% ở B0 nhưng giảm xuống 0% ở G4-025. Những trường hợp suy giảm lớn có thể bù trừ lợi ích của các episode tăng, khiến mIoU chung vẫn thấp hơn baseline.

Ngoài ra, hai phương pháp có cùng IoU không nhất thiết tạo ra cùng một mặt nạ. Với một seed duy nhất và chưa kiểm chứng trọng số lambda trên tập độc lập, nhóm em chưa có đủ bằng chứng để kết luận GL-INSID3 vượt INSID3 gốc.

## Slide 21. Kết luận

Qua đề tài, nhóm em đã tái lập INSID3, triển khai MP-INSID3 và GL-INSID3, đồng thời đánh giá sáu cấu hình trên đầy đủ bốn fold của COCO và PASCAL-Part.

Kết quả cho thấy việc dùng nhiều prototype cục bộ có thể biểu diễn chi tiết hơn foreground tham chiếu, nhưng chất lượng biểu diễn này chưa bảo đảm mIoU cao hơn trên ảnh truy vấn. M4 thực tế làm giảm mIoU trên cả hai bộ dữ liệu.

Bằng cách lọc những prototype có ít patch hỗ trợ và kết hợp thông tin toàn cục, GL-INSID3 đã phục hồi phần lớn mức suy giảm. G4-025 là biến thể cải tiến tốt nhất trong thực nghiệm, đạt 54,21% mIoU trên COCO và 48,21% trên PASCAL-Part.

Đóng góp chính của đề tài là làm rõ ảnh hưởng của cách biểu diễn prototype đối với khả năng khái quát trong in-context segmentation. Kết quả ở một số lớp và episode cho thấy tiềm năng của biểu diễn global-local, dù mIoU tổng thể vẫn thấp hơn baseline khoảng 0,06 điểm phần trăm trên cả hai bộ dữ liệu.

## Slide 22. Hạn chế và hướng phát triển

Đề tài hiện còn một số hạn chế.

Thứ nhất, các thực nghiệm mới sử dụng seed 0. Nhóm em cần đánh giá với nhiều seed và mở rộng sang LVIS để kiểm tra độ ổn định của kết quả. Đồng thời, cần sử dụng quy trình chọn trọng số lambda độc lập với tập đánh giá để kiểm chứng khả năng khái quát của G4-025.

Thứ hai, GL-INSID3 hiện dùng cùng một trọng số lambda cho mọi ảnh tham chiếu. Hướng phát triển tiếp theo là xác định lambda thích nghi dựa trên số patch foreground, kích thước cụm, số prototype hiệu dụng và mức độ đa dạng của đặc trưng.

Cuối cùng, nhóm em cần lưu lại ảnh tham chiếu, ảnh truy vấn và mặt nạ dự đoán. Việc ghi thêm vùng ứng viên, cụm seed và các cụm được hợp nhất sẽ giúp xác định cụ thể những bước gây ra lỗi phân đoạn, từ đó phát triển phương pháp dựa trên nguyên nhân quan sát được.

## Slide 23. Tài liệu tham khảo và kết thúc

Trên đây là toàn bộ nội dung đồ án của nhóm em. Các tài liệu tham khảo chính gồm công trình INSID3 của Cuttano và cộng sự, DINOv3 của Siméoni và cộng sự, cùng các nghiên cứu về prototype mixture và adaptive prototype trong few-shot segmentation.

Phần số liệu thực nghiệm và phân tích chi tiết được tổng hợp trong báo cáo GL-INSID3 Full Results Report của nhóm.

Nhóm em xin chân thành cảm ơn thầy cô và các bạn đã lắng nghe. Nhóm em rất mong nhận được câu hỏi và góp ý để có thể hoàn thiện đề tài hơn.
